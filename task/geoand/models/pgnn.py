"""Official P-GNN anchor preprocessing and encoder for coordinate-supervised dG training.

The backbone and anchor sampling follow Jiaxuan You's reference implementation
of "Position-aware Graph Neural Networks" (ICML 2019), commit
74a7d3ed4af435d74dccc7bb8751d3f1789c5bce (MIT license), mirrored at
downstream_task/pgnn_reference. tests/test_pgnn_geometry.py asserts exact
state/forward/gradient equivalence against those files.

Only the graph's unweighted shortest paths are used; coordinates and
Euclidean distances are never accepted here.
"""
import time
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

import torch
from torch import nn
from torch.nn import init
import torch.nn.functional as F

COMMIT = "74a7d3ed4af435d74dccc7bb8751d3f1789c5bce"


def official_anchor_sets(num_nodes, seed):
    """Official get_random_anchorset(n, c=1) on a private, seeded RNG stream."""
    if isinstance(num_nodes, bool) or not isinstance(num_nodes, int) or num_nodes < 2:
        raise ValueError("P-GNN anchor sampling requires an integer num_nodes >= 2")
    rng = np.random.RandomState(seed)
    m = int(np.log2(num_nodes))
    anchor_sets = []
    for i in range(m):
        anchor_size = int(num_nodes / np.exp2(i + 1))
        for _ in range(m):  # c=1: copy = int(c * m) anchor sets per size
            anchor_sets.append(rng.choice(num_nodes, size=anchor_size, replace=False))
    return anchor_sets


def _undirected_adjacency(edge_index, num_nodes):
    edges = edge_index.detach().cpu().numpy()
    if edges.ndim != 2 or edges.shape[0] != 2 or not np.issubdtype(edges.dtype, np.integer):
        raise ValueError("edge_index must have integer shape (2, E)")
    if edges.size and (edges.min() < 0 or edges.max() >= num_nodes):
        raise ValueError("Invalid node index")
    adjacency = csr_matrix((np.ones(edges.shape[1], np.int8), edges), shape=(num_nodes, num_nodes))
    adjacency = adjacency + adjacency.T  # addition merges duplicate entries
    adjacency.data = np.ones_like(adjacency.data)
    adjacency.sort_indices()
    return adjacency


def _multi_source_bfs(adjacency, sources, num_nodes):
    """Exact multi-source BFS with FIFO claim order.

    All sources enter the traversal in anchor-member order; a node is claimed
    by the earliest claimant, so equal-distance ties resolve to the first
    member in set order. This reproduces official get_dist_max, whose torch.max
    keeps the first maximal member. Returns per-node hop distance and owner.
    """
    indptr, indices = adjacency.indptr, adjacency.indices
    distances = np.full(num_nodes, -1, dtype=np.int64)
    owner = np.full(num_nodes, -1, dtype=np.int64)
    sources = np.asarray(sources, dtype=np.int64)
    distances[sources] = 0
    owner[sources] = sources
    frontier = sources
    level = 0
    while frontier.size:
        level += 1
        starts = indptr[frontier]
        counts = indptr[frontier + 1] - starts
        total = int(counts.sum())
        new_nodes = np.empty(0, dtype=np.int64)
        new_claimants = np.empty(0, dtype=np.int64)
        if total:
            offsets = np.repeat(np.cumsum(counts) - counts, counts)
            slots = np.repeat(starts, counts) + np.arange(total, dtype=np.int64) - offsets
            neighbors = indices[slots].astype(np.int64, copy=False)
            claimants = np.repeat(frontier, counts)
            fresh = distances[neighbors] < 0
            new_nodes = neighbors[fresh]
            new_claimants = claimants[fresh]
        if not new_nodes.size:
            break
        # Scatter in reverse so the earliest claimant overwrites last and wins.
        distances[new_nodes[::-1]] = level
        owner[new_nodes[::-1]] = owner[new_claimants[::-1]]
        _, first_position = np.unique(new_nodes, return_index=True)
        frontier = new_nodes[np.sort(first_position)]  # keep first-claim order
    return distances, owner


def anchor_features(edge_index, num_nodes, seed=0):
    """Sample official anchor sets and compute message-passing inputs from hops.

    Returns (dists_max, dists_argmax, metadata): per anchor set, the weight
    1/(1+hops) to the nearest member (official precompute_dist_data semantics)
    and that member's node index (torch.max first-index tie rule).
    """
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)) or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    if num_nodes < 2:
        raise ValueError("P-GNN requires at least two nodes")
    start = time.perf_counter()
    adjacency = _undirected_adjacency(edge_index, num_nodes)
    components = connected_components(adjacency, directed=False, return_labels=False)
    if components != 1:
        raise ValueError(f"P-GNN needs a connected undirected graph; found {components} components. "
                         "No silent node removal, Euclidean-distance filling or graph rewiring is performed.")
    anchors = official_anchor_sets(num_nodes, seed)
    weights = np.empty((num_nodes, len(anchors)), dtype=np.float32)
    closest = np.empty((num_nodes, len(anchors)), dtype=np.int64)
    for column, members in enumerate(anchors):
        distances, owner = _multi_source_bfs(adjacency, members, num_nodes)
        if (distances < 0).any():
            raise ValueError("Disconnected graph or empty anchor set")
        weights[:, column] = 1.0 / (distances + 1)
        closest[:, column] = owner
    if not (np.isfinite(weights).all() and (closest >= 0).all()):
        raise ValueError("Nonfinite anchor features")
    return torch.from_numpy(weights), torch.from_numpy(closest), {
        "official_commit": COMMIT, "anchor_sets": [list(map(int, members)) for members in anchors],
        "anchor_count": len(anchors), "c": 1, "m": int(np.log2(num_nodes)),
        "resample_each_epoch": False, "distance": "exact_unweighted_shortest_path",
        "weight": "1/(1+distance)", "ties": "first_anchor_member (torch.max semantics)",
        "preprocessing_seconds": time.perf_counter() - start,
        "disconnected_policy": "error", "original_coordinates_used_for_features": False,
    }


class PGNN_layer(nn.Module):
    """Official PGNN_layer: message passing only from each anchor set's nearest node."""

    def __init__(self, input_dim, output_dim, dist_trainable=True):
        super(PGNN_layer, self).__init__()
        self.input_dim = input_dim
        self.dist_trainable = dist_trainable

        if self.dist_trainable:
            self.dist_compute = Nonlinear(1, output_dim, 1)

        self.linear_hidden = nn.Linear(input_dim*2, output_dim)
        self.linear_out_position = nn.Linear(output_dim, 1)
        self.act = nn.ReLU()

        for m in self.modules():
            if isinstance(m, nn.Linear):
                m.weight.data = init.xavier_uniform_(m.weight.data, gain=nn.init.calculate_gain('relu'))
                if m.bias is not None:
                    m.bias.data = init.constant_(m.bias.data, 0.0)

    def forward(self, feature, dists_max, dists_argmax):
        if self.dist_trainable:
            dists_max = self.dist_compute(dists_max.unsqueeze(-1)).squeeze()

        subset_features = feature[dists_argmax.flatten(), :]
        subset_features = subset_features.reshape((dists_argmax.shape[0], dists_argmax.shape[1],
                                                   feature.shape[1]))
        messages = subset_features * dists_max.unsqueeze(-1)

        self_feature = feature.unsqueeze(1).repeat(1, dists_max.shape[1], 1)
        messages = torch.cat((messages, self_feature), dim=-1)

        messages = self.linear_hidden(messages).squeeze()
        messages = self.act(messages)  # n*m*d

        out_position = self.linear_out_position(messages).squeeze(-1)  # n*m_out
        out_structure = torch.mean(messages, dim=1)  # n*d

        return out_position, out_structure


class Nonlinear(nn.Module):
    """Official learnable distance transformation."""

    def __init__(self, input_dim, hidden_dim, output_dim):
        super(Nonlinear, self).__init__()

        self.linear1 = nn.Linear(input_dim, hidden_dim)
        self.linear2 = nn.Linear(hidden_dim, output_dim)
        self.act = nn.ReLU()

        for m in self.modules():
            if isinstance(m, nn.Linear):
                m.weight.data = init.xavier_uniform_(m.weight.data, gain=nn.init.calculate_gain('relu'))
                if m.bias is not None:
                    m.bias.data = init.constant_(m.bias.data, 0.0)

    def forward(self, x):
        x = self.linear1(x)
        x = self.act(x)
        x = self.linear2(x)
        return x


class PGNN(torch.nn.Module):
    """Official PGNN network; reads data.x, data.dists_max and data.dists_argmax."""

    def __init__(self, input_dim, feature_dim, hidden_dim, output_dim,
                 feature_pre=True, layer_num=2, dropout=True, **kwargs):
        super(PGNN, self).__init__()
        self.feature_pre = feature_pre
        self.layer_num = layer_num
        self.dropout = dropout
        if layer_num == 1:
            hidden_dim = output_dim
        if feature_pre:
            self.linear_pre = nn.Linear(input_dim, feature_dim)
            self.conv_first = PGNN_layer(feature_dim, hidden_dim)
        else:
            self.conv_first = PGNN_layer(input_dim, hidden_dim)
        if layer_num > 1:
            self.conv_hidden = nn.ModuleList([PGNN_layer(hidden_dim, hidden_dim) for i in range(layer_num - 2)])
            self.conv_out = PGNN_layer(hidden_dim, output_dim)

    def forward(self, data):
        x = data.x
        if self.feature_pre:
            x = self.linear_pre(x)
        x_position, x = self.conv_first(x, data.dists_max, data.dists_argmax)
        if self.layer_num == 1:
            return x_position
        if self.dropout:
            x = F.dropout(x, training=self.training)
        for i in range(self.layer_num - 2):
            _, x = self.conv_hidden[i](x, data.dists_max, data.dists_argmax)
            if self.dropout:
                x = F.dropout(x, training=self.training)
        x_position, x = self.conv_out(x, data.dists_max, data.dists_argmax)
        x_position = F.normalize(x_position, p=2, dim=-1)
        return x_position


class PGNNEncoder(nn.Module):
    """Official two-layer P-GNN backbone plus a Linear(anchor_count, output_dim) head.

    The backbone (including its final row L2 normalization) is the official
    architecture verbatim; the head adapts the K-dimensional anchor-position
    output to this pipeline's 2D coordinate regression. No second normalization
    is applied because dG is scale sensitive. The head initializes in a forked
    RNG stream so backbone initialization and training dropout draws match the
    official headless model exactly. input_dim=1 with an all-ones column
    reproduces the official feature-free treatment (email dataset /
    --rm_feature mode).
    """
    num_scale_branches = 0
    num_dropout_sites = 1

    def __init__(self, anchor_count, output_dim=2, input_dim=5):
        super().__init__()
        for name, value in (("anchor_count", anchor_count), ("output_dim", output_dim),
                            ("input_dim", input_dim)):
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        self.anchor_count = anchor_count
        self.backbone = PGNN(input_dim=input_dim, feature_dim=32, hidden_dim=32, output_dim=32,
                             feature_pre=True, layer_num=2, dropout=True)
        with torch.random.fork_rng(devices=[]):
            self.head = nn.Linear(anchor_count, output_dim)

    def forward(self, data, return_scales=False):
        if data.dists_max.shape != (data.x.shape[0], self.anchor_count):
            raise ValueError(f"Expected {self.anchor_count} anchor-set columns")
        coordinates = self.head(self.backbone(data))
        return (coordinates, ()) if return_scales else coordinates
