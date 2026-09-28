import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import SAGEConv

class BCSkip(nn.Module):
    """BC+position-skip encoder, ported for coordinate-supervised dG training.

    data.x: raw global counts (2) + preprocessed structural statistics (3).
    data.positions: standardized log1p graph-hop landmark distances.
    No walk decoder/loss is part of this geometry encoder.

    ablation=None keeps both branches. "main_only" drops the position-skip
    head (trunk output alone, i.e. the original BC encoder); "skip_only"
    drops the GraphSAGE trunk/gates (position projection + skip alone).
    The default construction order and RNG stream are unchanged so the
    downstream weight-equivalence test still holds bit-for-bit.
    """
    num_scale_branches = 2
    num_dropout_sites = 2

    def __init__(self, landmarks=500, output_dim=2, ablation=None):
        super().__init__()
        for name, value in (("landmarks", landmarks), ("output_dim", output_dim)):
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if ablation not in (None, "main_only", "skip_only"):
            raise ValueError(f"Unknown BCSkip ablation: {ablation!r}")
        self.landmarks = landmarks
        self.ablation = ablation
        if ablation == "skip_only":
            self.num_scale_branches = 0
            self.num_dropout_sites = 0
        self.position_projection = nn.Sequential(nn.Linear(landmarks, 32), nn.LeakyReLU())
        self.layers = nn.ModuleList()
        if ablation != "skip_only":
            for ni, no in ((37, 128), (128, 128), (128, 64)):
                conv = SAGEConv(ni, no)
                conv.lin_l.weight.data.normal_(0, 1e-3)
                conv.lin_r.weight.data.normal_(0, 1e-3)
                self.layers.append(conv)
            self.output_mlp = nn.Sequential(nn.Linear(64, 32), nn.LeakyReLU(), nn.Linear(32, output_dim))
            self.gates = nn.ModuleList()
            with torch.random.fork_rng(devices=[]):
                self.gates.extend([nn.Linear(3, 128), nn.Linear(3, 128)])
        if ablation != "main_only":
            with torch.random.fork_rng(devices=[]):
                self.position_skip = nn.Sequential(nn.Linear(32, 32), nn.LeakyReLU(), nn.Linear(32, output_dim))
                if ablation is None:
                    nn.init.zeros_(self.position_skip[-1].weight)
                    nn.init.zeros_(self.position_skip[-1].bias)
                # skip_only keeps the default init: a zero head makes the first
                # epoch output identically zero, and the Procrustes dG gradient
                # is degenerate (1/sigma terms) for an all-zero prediction.

    def forward(self, data, return_scales=False):
        if data.x.ndim != 2 or data.x.shape[1] != 5:
            raise ValueError("BCSkip expects 2 global + 3 structural fields")
        if data.positions.shape != (data.x.shape[0], self.landmarks):
            raise ValueError("Invalid landmark feature shape")
        if self.ablation == "skip_only":
            z = self.position_skip(self.position_projection(data.positions))
            return (z, ()) if return_scales else z
        structural = data.x[:, 2:]
        fields = torch.cat((torch.log1p(data.x[:, :2]), structural), 1)
        x = torch.cat((fields, self.position_projection(data.positions)), 1)
        scales = []
        for i, layer in enumerate(self.layers):
            x = layer(x, data.edge_index)
            if i < 2:
                scale = self.gates[i](structural)
                scales.append(scale)
                x = x * (1 + scale)
            x = F.leaky_relu(x)
            if i < 2:
                x = F.dropout(x, p=.3, training=self.training)
        z = self.output_mlp(x)
        if self.ablation != "main_only":
            z = z + self.position_skip(self.position_projection(data.positions))
        return (z, tuple(scales)) if return_scales else z
