import os
import random
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import eigs
from scipy.sparse.csgraph import shortest_path

import torch
import torch.nn.functional as F
import torch.nn as nn
from torch_geometric.nn import SAGEConv

def seed_everything(seed=0):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

class Net(nn.Module):
    def __init__(self):
        super(Net, self).__init__()
        self.main = nn.Sequential(
            nn.Linear(1, 128),
            nn.LeakyReLU(),
            nn.Linear(128, 128),
            nn.LeakyReLU(),
            nn.Linear(128, 128),
            nn.LeakyReLU(),
            nn.Linear(128, 1),
            nn.Softplus(),
        )

    def forward(self, input):
        return self.main(input)

class MLP(nn.Module):
    def __init__(self, in_channels, out_channels, mid_channels=128):
        super(MLP, self).__init__()
        self.main = nn.Sequential(
            nn.Linear(in_channels, mid_channels),
            nn.LeakyReLU(),
            nn.Linear(mid_channels, out_channels),
        )

    def forward(self, input):
        x = self.main(input)
        return x

class PositionMLP(nn.Module):
    """Landmark-hop features -> 32 -> 32 -> coordinates; no message passing.

    This ports the downstream position-only architecture, not its BCE objective
    or checkpoint. Geometry training uses a fresh, nonzero-initialized 2D head.
    data.x must contain precomputed, standardized log1p landmark distances.
    """
    num_scale_branches = 0
    num_dropout_sites = 0

    def __init__(self, landmarks=500, output_dim=2):
        super().__init__()
        for name, value in (("landmarks", landmarks), ("output_dim", output_dim)):
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        self.landmarks = landmarks
        self.position_projection = nn.Sequential(nn.Linear(landmarks, 32), nn.LeakyReLU())
        self.position_skip = nn.Sequential(nn.Linear(32, 32), nn.LeakyReLU(), nn.Linear(32, output_dim))

    def forward(self, data, return_scales=False):
        if data.x.ndim != 2 or data.x.shape[1] != self.landmarks:
            raise ValueError(f"Expected {self.landmarks} landmark feature columns")
        z = self.position_skip(self.position_projection(data.x))
        return (z, ()) if return_scales else z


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


class GraphSAGE(torch.nn.Module):
    def __init__(self, m):
        super(GraphSAGE, self).__init__()
        self.conv1 = SAGEConv(m + 2, 128)
        self.conv1.lin_l.weight.data.normal_(0, 1e-3)
        self.conv1.lin_r.weight.data.normal_(0, 1e-3)

        self.conv2 = SAGEConv(128, 128)
        self.conv2.lin_l.weight.data.normal_(0, 1e-3)
        self.conv2.lin_r.weight.data.normal_(0, 1e-3)

        self.conv3 = SAGEConv(128, 2)
        self.conv3.lin_l.weight.data.normal_(0, 1e-3)
        self.conv3.lin_r.weight.data.normal_(0, 1e-3)

    def forward(self, data):
        x, edge_index = data.x, data.edge_index
        x = self.conv1(x, edge_index)
        x = F.leaky_relu(x)
        x = F.dropout(x, training=self.training)
        x = self.conv2(x, edge_index)
        x = F.leaky_relu(x)
        x = F.dropout(x, training=self.training)
        x = self.conv3(x, edge_index)
        return x

class GraphSAGE_SimpleScale(torch.nn.Module):
    """Density-scaled GraphSAGE with selectable first-layer inputs.

    data.x always contains [avg_degree, n, spectral, degree, clustering].
    The last three columns also drive all scale branches in every mode.
    num_layers counts neighbor-aggregating SAGEConv operations. At depths 1/2,
    removed graph convolutions become pointwise Linear layers; depths >3 insert
    128-to-128 SAGEConv + LeakyReLU blocks before the final 64-channel projection.
    The first two density gates and dropout sites are retained at every depth.
    By default each extra 128-channel layer has an independent density gate,
    applied before LeakyReLU. Set scale_extra_layers=False for the legacy model.
    dropout_extra_layers=True applies dropout after every extra activation.
    The final 64-channel projection and output MLP never receive dropout.
    """

    INPUT_DIMS = {"global": 2, "local": 3, "global_local": 5}

    def __init__(self, input_features="global", num_layers=3, scale_extra_layers=True,
                 dropout_p=0.3, dropout_extra_layers=False):
        super(GraphSAGE_SimpleScale, self).__init__()
        if input_features not in self.INPUT_DIMS:
            raise ValueError(f"Unknown input_features: {input_features!r}; expected one of {tuple(self.INPUT_DIMS)}")
        if not isinstance(num_layers, int) or isinstance(num_layers, bool) or num_layers < 1:
            raise ValueError("num_layers must be a positive integer")
        if not isinstance(scale_extra_layers, bool):
            raise ValueError("scale_extra_layers must be a boolean")
        if not isinstance(dropout_extra_layers, bool):
            raise ValueError("dropout_extra_layers must be a boolean")
        if (isinstance(dropout_p, bool) or not isinstance(dropout_p, (int, float))
                or not 0 <= dropout_p < 1):
            raise ValueError("dropout_p must be a finite number in [0, 1)")
        self.dropout_p = float(dropout_p)
        self.dropout_extra_layers = dropout_extra_layers
        self.input_features = input_features
        self.num_layers = num_layers
        self.scale_extra_layers = scale_extra_layers
        self.conv1 = SAGEConv(self.INPUT_DIMS[input_features], 128)
        self.conv1.lin_l.weight.data.normal_(0, 1e-3)
        self.conv1.lin_r.weight.data.normal_(0, 1e-3)
        self.scale1 = nn.Linear(3, 128)

        self.conv2 = SAGEConv(128, 128)
        self.conv2.lin_l.weight.data.normal_(0, 1e-3)
        self.conv2.lin_r.weight.data.normal_(0, 1e-3)
        self.scale2 = nn.Linear(3, 128)

        self.conv3 = SAGEConv(128, 64)
        self.conv3.lin_l.weight.data.normal_(0, 1e-3)
        self.conv3.lin_r.weight.data.normal_(0, 1e-3)

        self.output_mlp = nn.Sequential(
            nn.Linear(64, 32),
            nn.LeakyReLU(),
            nn.Linear(32, 2)
        )

        # Build the original three-layer model first so shared parameters keep
        # exactly the same initialization at every depth. Preserve the RNG state
        # used by training dropout when constructing depth-specific modules.
        self.extra_convs = nn.ModuleList()
        self.extra_scales = nn.ModuleList()
        with torch.random.fork_rng(devices=[]):
            if num_layers == 1:
                self.conv2 = self._pointwise_replacement(self.conv2)
            if num_layers < 3:
                self.conv3 = self._pointwise_replacement(self.conv3)
            for _ in range(max(0, num_layers - 3)):
                conv = SAGEConv(128, 128)
                conv.lin_l.weight.data.normal_(0, 1e-3)
                conv.lin_r.weight.data.normal_(0, 1e-3)
                self.extra_convs.append(conv)
            # Initialize gates AFTER all extra convolutions so enabling scaling
            # preserves every shared weight, including the last extra conv.
            if scale_extra_layers:
                self.extra_scales.extend(nn.Linear(3, 128) for _ in self.extra_convs)

    @property
    def num_scale_branches(self):
        return 2 + len(self.extra_scales)

    @property
    def num_dropout_sites(self):
        """Number of active feature-dropout sites during training."""
        return (2 + len(self.extra_convs) * self.dropout_extra_layers) if self.dropout_p > 0 else 0

    @staticmethod
    def _pointwise_replacement(conv):
        """Remove neighbor aggregation while retaining the feature dimensions.

        The initial linear map equals this SAGE layer on a self-loop-only graph.
        Both density gates and all original activation/dropout sites are kept.
        """
        linear = nn.Linear(conv.in_channels, conv.out_channels)
        with torch.no_grad():
            linear.weight.copy_(conv.lin_l.weight + conv.lin_r.weight)
            linear.bias.copy_(conv.lin_l.bias)
        return linear

    def forward(self, data, return_scales=False):
        x, edge_index = data.x, data.edge_index
        if x.ndim != 2 or x.shape[1] != 5:
            raise ValueError("Expected data.x with 5 columns: 2 global + 3 structural features")
        density = x[:, -3:]
        if self.input_features == "global":
            features = x[:, :2]
        elif self.input_features == "local":
            features = density
        else:
            features = x

        x = self.conv1(features, edge_index)
        s1 = self.scale1(density)
        x = x * (1 + s1)
        x = F.leaky_relu(x)
        x = F.dropout(x, p=self.dropout_p, training=self.training)

        x = self.conv2(x, edge_index) if isinstance(self.conv2, SAGEConv) else self.conv2(x)
        s2 = self.scale2(density)
        x = x * (1 + s2)
        x = F.leaky_relu(x)
        x = F.dropout(x, p=self.dropout_p, training=self.training)

        for index, conv in enumerate(self.extra_convs):
            x = conv(x, edge_index)
            if self.scale_extra_layers:
                x = x * (1 + self.extra_scales[index](density))
            x = F.leaky_relu(x)
            if self.dropout_extra_layers:
                x = F.dropout(x, p=self.dropout_p, training=self.training)
        x = self.conv3(x, edge_index) if isinstance(self.conv3, SAGEConv) else self.conv3(x)
        x = F.leaky_relu(x)
        x = self.output_mlp(x)
        
        if return_scales:
            return x, s1, s2
        return x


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


def moon(n):
    m = int(n / 2)
    t = np.pi * np.random.rand(2 * m, 1)
    x = 6 * np.cos(t)
    y = 6 * np.sin(t)
    z = np.hstack([x, y])
    a = np.random.randn(m, 2) + z[:m]
    b = np.random.randn(m, 2) + np.array([6, 0]) + z[m:] * np.array([1, -1])
    x = np.concatenate([a, b]) * 0.15
    n = len(x)
    return x, n

def stationary(A):
    eig = eigs(A.T)
    ind = eig[0].real.argsort()[-1]
    est = eig[1][:, ind].real
    pr = est / est.sum() * A.shape[0]
    return pr

def reconstruct(K, pr, n, m, fr, to):
    selected = np.random.choice(np.arange(n), m, replace=False)
    unselected = np.array(list(set(np.arange(n)) - set(selected)))
    s = (K / (pr * n * n)) ** 0.25
    W = csr_matrix((s.repeat(K), (fr, to)))
    spd = shortest_path(W, indices=selected)
    pos_inf = (spd == np.inf)
    spd[pos_inf] = 0
    spd[pos_inf] = spd.max()
    selected_spd = spd[:, selected]
    sspd = (selected_spd + selected_spd.T) / 2
    sspd = sspd ** 2
    H = np.eye(m) - np.ones(m) / n
    Ker = - H @ sspd @ H / 2
    w, v = np.linalg.eigh(Ker)
    rec_unnormalized = v[:, -2:] @ np.diag(w[-2:])
    rec_orig = np.zeros((n, 2))
    rec_orig[selected] = rec_unnormalized
    rec_orig[unselected] = rec_unnormalized[spd[:, unselected].argmin(0)]
    return rec_orig

def dG(A, B):
    S = A.T @ B
    U, Sigma, V = torch.svd(S)
    R = U @ V.T
    AR = A @ R
    return ((AR - B) ** 2).sum(1).mean()
