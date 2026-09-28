import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GINConv, GATConv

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

class GIN(torch.nn.Module):
    def __init__(self, m=None, *, input_dim=None):
        super(GIN, self).__init__()

        def init_weights(layer):
            if type(layer) == nn.Linear:
                layer.weight.data.normal_(0, 1e-3)

        self.mlp1 = MLP(input_dim if input_dim is not None else m + 2, 128)
        self.conv1 = GINConv(self.mlp1)
        self.mlp1.main.apply(init_weights)
        self.mlp2 = MLP(128, 128)
        self.conv2 = GINConv(self.mlp2)
        self.mlp2.main.apply(init_weights)
        self.mlp3 = MLP(128, 2)
        self.conv3 = GINConv(self.mlp3)
        self.mlp3.main.apply(init_weights)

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

class GAT(torch.nn.Module):
    def __init__(self, m=None, *, input_dim=None):
        super(GAT, self).__init__()
        self.conv1 = GATConv(input_dim if input_dim is not None else m + 2, 16, heads=8)
        if hasattr(self.conv1, 'lin_src') and self.conv1.lin_src is not None:
            self.conv1.lin_src.weight.data.normal_(0, 1e-3)
        if hasattr(self.conv1, 'lin_dst') and self.conv1.lin_dst is not None:
            self.conv1.lin_dst.weight.data.normal_(0, 1e-3)
        if hasattr(self.conv1, 'lin') and self.conv1.lin is not None:
            self.conv1.lin.weight.data.normal_(0, 1e-3)
            
        self.conv2 = GATConv(128, 16, heads=8)
        if hasattr(self.conv2, 'lin_src') and self.conv2.lin_src is not None:
            self.conv2.lin_src.weight.data.normal_(0, 1e-3)
        if hasattr(self.conv2, 'lin_dst') and self.conv2.lin_dst is not None:
            self.conv2.lin_dst.weight.data.normal_(0, 1e-3)
        if hasattr(self.conv2, 'lin') and self.conv2.lin is not None:
            self.conv2.lin.weight.data.normal_(0, 1e-3)
            
        self.conv3 = GATConv(128, 2, heads=1)
        if hasattr(self.conv3, 'lin_src') and self.conv3.lin_src is not None:
            self.conv3.lin_src.weight.data.normal_(0, 1e-3)
        if hasattr(self.conv3, 'lin_dst') and self.conv3.lin_dst is not None:
            self.conv3.lin_dst.weight.data.normal_(0, 1e-3)
        if hasattr(self.conv3, 'lin') and self.conv3.lin is not None:
            self.conv3.lin.weight.data.normal_(0, 1e-3)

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

def node_identifiers(n, m, device):
    """Exactly eye(n)[:, randperm(n)[:m]], without allocating an N x N eye."""
    selected = torch.randperm(n)[:m].to(device)
    identifiers = torch.zeros((n, m), device=device)
    identifiers[selected, torch.arange(m, device=device)] = 1
    return identifiers
