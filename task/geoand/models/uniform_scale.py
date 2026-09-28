import torch
import torch.nn as nn
from torch_geometric.nn import SAGEConv

from geoand.models.simple_scale import GraphSAGE_SimpleScale


class ScaledSAGEBlock(nn.Module):
    """One graph aggregation, one structural gate and one feature dropout."""
    def __init__(self, in_channels, dropout_p):
        super().__init__()
        self.conv = SAGEConv(in_channels, 128)
        self.conv.lin_l.weight.data.normal_(0, 1e-3)
        self.conv.lin_r.weight.data.normal_(0, 1e-3)
        self.scale = nn.Linear(3, 128)
        self.activation = nn.LeakyReLU()
        self.dropout = nn.Dropout(dropout_p)

    def forward(self, x, edge_index, density):
        scale = self.scale(density)
        x = self.conv(x, edge_index) * (1 + scale)
        return self.dropout(self.activation(x)), scale


class GraphSAGE_UniformScale(nn.Module):
    """L identical 128D graph blocks and a pointwise 128->64->32->2 head.

    At every depth, each SAGEConv owns exactly one Linear(3,128) density
    gate and one dropout site. There are no shallow pointwise replacements.
    With a fixed seed, common block prefixes and the whole output head have
    identical initial parameters across depths. Initial training RNG state is
    also preserved; subsequent dropout draws still depend on model depth.
    """
    INPUT_DIMS = GraphSAGE_SimpleScale.INPUT_DIMS

    def __init__(self, input_features="global_local", num_layers=4, dropout_p=0.3):
        super().__init__()
        if input_features not in self.INPUT_DIMS:
            raise ValueError(f"Unknown input_features: {input_features!r}")
        if not isinstance(num_layers, int) or isinstance(num_layers, bool) or num_layers < 1:
            raise ValueError("num_layers must be a positive integer")
        if isinstance(dropout_p, bool) or not isinstance(dropout_p, (int, float)) or not 0 <= dropout_p < 1:
            raise ValueError("dropout_p must be a finite number in [0, 1)")
        self.input_features = input_features
        self.num_layers = num_layers
        self.dropout_p = float(dropout_p)
        # The common head is initialized before depth-dependent blocks.
        self.output_mlp = nn.Sequential(
            nn.Linear(128, 64), nn.LeakyReLU(),
            nn.Linear(64, 32), nn.LeakyReLU(), nn.Linear(32, 2))
        self.blocks = nn.ModuleList()
        # Construct whole blocks in order: every common prefix (including gates)
        # is identical regardless of how many later blocks are appended.
        with torch.random.fork_rng(devices=[]):
            for index in range(num_layers):
                channels = self.INPUT_DIMS[input_features] if index == 0 else 128
                self.blocks.append(ScaledSAGEBlock(channels, self.dropout_p))

    @property
    def num_scale_branches(self):
        return len(self.blocks)

    @property
    def num_dropout_sites(self):
        return len(self.blocks) if self.dropout_p > 0 else 0

    def forward(self, data, return_scales=False):
        if data.x.ndim != 2 or data.x.shape[1] != 5:
            raise ValueError("Expected data.x with 5 columns: 2 global + 3 structural features")
        density = data.x[:, -3:]
        features = (data.x[:, :2] if self.input_features == "global" else
                    density if self.input_features == "local" else data.x)
        scales = []
        for block in self.blocks:
            features, scale = block(features, data.edge_index, density)
            if return_scales:
                scales.append(scale)
        prediction = self.output_mlp(features)
        return (prediction, tuple(scales)) if return_scales else prediction
