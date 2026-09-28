import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import SAGEConv


class GraphSAGE_SimpleScale(nn.Module):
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
