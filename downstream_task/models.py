"""Graph-only GNN encoders; output dimension is 8 for the ICML linear probe."""
import torch
from torch import nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv, GCNConv, GINConv, PNAConv, SAGEConv

METHODS = ("icml2023", "paper_input_lr", "structural_lr", "gcn", "gat", "gin", "sage", "pna",
           "ours", "ours_uniform3")


def tiny_sage_weights(conv):
    conv.lin_l.weight.data.normal_(0, 1e-3)
    conv.lin_r.weight.data.normal_(0, 1e-3)


class Ours(nn.Module):
    """Port of GraphSAGE_SimpleScale: only the output dimension is generalized.

    Base input, centrality clipping, three structure descriptors, layer widths,
    SAGE initialization, activations and dropout follow the existing model.
    """
    def __init__(self, dim=8):
        super().__init__()
        self.conv1 = SAGEConv(2, 128)
        tiny_sage_weights(self.conv1)
        self.scale1 = nn.Linear(3, 128)
        self.conv2 = SAGEConv(128, 128)
        tiny_sage_weights(self.conv2)
        self.scale2 = nn.Linear(3, 128)
        self.conv3 = SAGEConv(128, 64)
        tiny_sage_weights(self.conv3)
        self.output_mlp = nn.Sequential(nn.Linear(64, 32), nn.LeakyReLU(), nn.Linear(32, dim))

    def forward(self, graph):
        x = self.conv1(graph.base, graph.edge_index)
        x = F.leaky_relu(x * (1 + self.scale1(graph.structural)))
        x = F.dropout(x, p=0.3, training=self.training)
        x = self.conv2(x, graph.edge_index)
        x = F.leaky_relu(x * (1 + self.scale2(graph.structural)))
        x = F.dropout(x, p=0.3, training=self.training)
        x = F.leaky_relu(self.conv3(x, graph.edge_index))
        return self.output_mlp(x)


class UniformScaledSAGEBlock(nn.Module):
    """One complete block from the selected uniform-depth architecture."""
    def __init__(self, in_channels, dropout_p=0.3):
        super().__init__()
        self.conv = SAGEConv(in_channels, 128)
        tiny_sage_weights(self.conv)
        self.scale = nn.Linear(3, 128)
        self.activation = nn.LeakyReLU()
        self.dropout = nn.Dropout(dropout_p)

    def forward(self, x, edge_index, structural):
        scale = self.scale(structural)
        x = self.conv(x, edge_index) * (1 + scale)
        return self.dropout(self.activation(x))


class OursUniform3(nn.Module):
    """Port of configs/depth_dropout.yaml with an 8-D downstream head.

    This is the selected three-layer GraphSAGE_UniformScale architecture:
    full five-field input, three complete 128-D graph/scale/dropout blocks,
    followed by the pointwise 128->64->32->dim output head.
    """
    def __init__(self, dim=8, dropout_p=0.3):
        super().__init__()
        # Match GraphSAGE_UniformScale's construction order exactly. In
        # particular, the common output head is initialized before the blocks.
        self.output_mlp = nn.Sequential(
            nn.Linear(128, 64), nn.LeakyReLU(),
            nn.Linear(64, 32), nn.LeakyReLU(), nn.Linear(32, dim))
        self.blocks = nn.ModuleList()
        with torch.random.fork_rng(devices=[]):
            for index in range(3):
                self.blocks.append(UniformScaledSAGEBlock(5 if index == 0 else 128, dropout_p))

    def forward(self, graph):
        structural = graph.structural
        x = torch.cat((graph.base, structural), dim=1)
        for block in self.blocks:
            x = block(x, graph.edge_index, structural)
        return self.output_mlp(x)


class Baseline(nn.Module):
    """Same graph-derived information as ours, concatenated as five input fields.

    Uses the same three-layer widths and output MLP. This keeps the GraphSAGE
    baseline informative and controls for simply supplying extra structure.
    """
    def __init__(self, method, degree, dim=8):
        super().__init__()
        def layer(in_dim, out_dim):
            if method == "sage":
                conv = SAGEConv(in_dim, out_dim)
                tiny_sage_weights(conv)
                return conv
            if method == "gcn":
                return GCNConv(in_dim, out_dim, cached=True)
            if method == "gat":
                return GATConv(in_dim, out_dim // 8, heads=8)
            if method == "gin":
                return GINConv(nn.Sequential(nn.Linear(in_dim, out_dim), nn.LeakyReLU(),
                                             nn.Linear(out_dim, out_dim)), train_eps=True)
            if method == "pna":
                histogram = torch.bincount(degree.cpu(), minlength=int(degree.max()) + 1)
                return PNAConv(in_dim, out_dim, aggregators=["mean", "min", "max", "std"],
                               scalers=["identity", "amplification", "attenuation"],
                               deg=histogram, towers=1, pre_layers=1, post_layers=1)
            raise ValueError(method)
        self.layers = nn.ModuleList((layer(5, 128), layer(128, 128), layer(128, 64)))
        self.output_mlp = nn.Sequential(nn.Linear(64, 32), nn.LeakyReLU(), nn.Linear(32, dim))

    def forward(self, graph):
        x = torch.cat((graph.base, graph.structural), dim=1)
        for i, conv in enumerate(self.layers):
            x = F.leaky_relu(conv(x, graph.edge_index))
            if i < 2:
                x = F.dropout(x, p=0.3, training=self.training)
        return self.output_mlp(x)


def make_model(method, graph, dim=8):
    if method == "ours":
        return Ours(dim)
    if method == "ours_uniform3":
        return OursUniform3(dim)
    return Baseline(method, graph.degree, dim)
