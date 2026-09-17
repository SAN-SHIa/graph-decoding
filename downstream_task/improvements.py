"""Predeclared graph-only A/B/C/BC variants. No labels enter this module."""
import hashlib
import time

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import shortest_path
import torch
from torch import nn
import torch.nn.functional as F
from torch_geometric.nn import SAGEConv

from models import Ours, tiny_sage_weights
from training import EdgeSampler

VARIANTS = ("a_stable", "b_landmark", "c_walk", "bc_landmark_walk",
            "control_landmark_sage", "control_landmark_mlp", "control_landmark_sage_walk")
POSITIONAL = set(VARIANTS) - {"a_stable", "c_walk"}
WALK = {"c_walk", "bc_landmark_walk", "control_landmark_sage_walk"}


def landmark_positions(graph, seed, landmarks=500):
    """Same anchor RNG as ICML, unweighted graph distances (no coordinates).

    ICML's undirected stationary scaling is constant across all edges, so
    unweighted distances contain the same shortest-path information up to scale.
    log1p and column standardization use graph information from all visible nodes.
    """
    start = time.perf_counter()
    n = graph.num_nodes
    selected = np.random.RandomState(seed).choice(n, min(n, landmarks), replace=False)
    edges = graph.edge_index.numpy()
    adjacency = sp.csr_matrix((np.ones(edges.shape[1]), edges), shape=(n, n))
    distances = shortest_path(adjacency, directed=False, unweighted=True, indices=selected).T
    if not np.isfinite(distances).all():
        raise ValueError("Landmark positions require a connected graph")
    transformed = np.log1p(distances)
    transformed = (transformed - transformed.mean(0)) / (transformed.std(0) + 1e-9)
    positions = np.ascontiguousarray(transformed, dtype=np.float32)
    return torch.from_numpy(positions), {
        "landmark_nodes": selected.tolist(), "landmarks": len(selected),
        "distance": "unweighted_graph_shortest_path", "normalization": "log1p_then_graph_column_zscore",
        "position_sha256": hashlib.sha256(positions.tobytes()).hexdigest(),
        "preprocessing_seconds": time.perf_counter() - start,
    }


def five_fields(graph, logarithmic=False):
    base = torch.log1p(graph.base) if logarithmic else graph.base
    return torch.cat((base, graph.structural), 1)


class StableScale(nn.Module):
    """A: three residual graph blocks, bounded gates, normalized messages."""
    def __init__(self, dim=8):
        super().__init__()
        self.input_projection = nn.Linear(5, 128)
        self.convs = nn.ModuleList(SAGEConv(128, 128) for _ in range(3))
        for conv in self.convs:
            tiny_sage_weights(conv)
        self.norms = nn.ModuleList(nn.LayerNorm(128) for _ in range(3))
        self.gates = nn.ModuleList(nn.Linear(3, 128) for _ in range(3))
        # Start all gates at one; the residual step starts small and is fixed.
        for gate in self.gates:
            nn.init.zeros_(gate.weight)
            nn.init.zeros_(gate.bias)
        self.output_mlp = nn.Sequential(nn.Linear(128, 64), nn.LeakyReLU(),
                                        nn.Linear(64, 32), nn.LeakyReLU(), nn.Linear(32, dim))

    def forward(self, graph, positions=None):
        x = self.input_projection(five_fields(graph, logarithmic=True))
        for conv, norm, gate in zip(self.convs, self.norms, self.gates):
            scale = torch.exp(0.5 * torch.tanh(gate(graph.structural)))
            message = F.leaky_relu(norm(conv(x, graph.edge_index)) * scale)
            x = x + 0.1 * F.dropout(message, p=0.3, training=self.training)
        return self.output_mlp(x)


class LandmarkEncoder(nn.Module):
    """B: 32-D learned distance projection + 5 graph fields, legacy-width head.

    Controls share the projection, head and common SAGE initialization. Gates
    are constructed under a forked RNG so removing them does not change dropout
    RNG or common weights. The MLP control replaces all neighbor aggregations.
    """
    def __init__(self, landmarks, dim=8, scaled=True, graph_layers=True):
        super().__init__()
        self.position_projection = nn.Sequential(nn.Linear(landmarks, 32), nn.LeakyReLU())
        self.graph_layers = graph_layers
        self.layers = nn.ModuleList()
        for ni, no in ((37, 128), (128, 128), (128, 64)):
            layer = SAGEConv(ni, no) if graph_layers else nn.Linear(ni, no)
            if graph_layers:
                tiny_sage_weights(layer)
            self.layers.append(layer)
        self.output_mlp = nn.Sequential(nn.Linear(64, 32), nn.LeakyReLU(), nn.Linear(32, dim))
        self.gates = nn.ModuleList()
        if scaled:
            with torch.random.fork_rng(devices=[]):
                self.gates.extend([nn.Linear(3, 128), nn.Linear(3, 128)])

    def forward(self, graph, positions):
        # Fixed log transform stabilizes global counts for every positional group.
        x = torch.cat((five_fields(graph, logarithmic=True), self.position_projection(positions)), 1)
        for i, layer in enumerate(self.layers):
            x = layer(x, graph.edge_index) if self.graph_layers else layer(x)
            if i < len(self.gates):
                x = x * (1 + self.gates[i](graph.structural))
            x = F.leaky_relu(x)
            if i < 2:
                x = F.dropout(x, p=0.3, training=self.training)
        return self.output_mlp(x)


def make_variant(method, dim=8, landmarks=500):
    if method == "a_stable":
        return StableScale(dim)
    if method == "c_walk":
        return Ours(dim)
    if method in POSITIONAL:
        return LandmarkEncoder(landmarks, dim, scaled=method in {"b_landmark", "bc_landmark_walk"},
                               graph_layers=method != "control_landmark_mlp")
    raise ValueError(method)


class WalkSampler:
    """Sample endpoints at lengths 2/4/8, never using node class labels.

    The same sampled unordered positive pair cannot also be a walk negative
    in that epoch; self pairs and actual edges are excluded from negatives.
    Higher-order proximity not sampled this epoch is not exhaustively excluded.
    """
    def __init__(self, graph, seed):
        self.n = graph.num_nodes
        edges = graph.edge_index.numpy()
        self.adjacency = sp.csr_matrix((np.ones(edges.shape[1]), edges), shape=(self.n, self.n))
        self.degree = np.diff(self.adjacency.indptr)
        if (self.degree == 0).any():
            raise ValueError("Random walks require nonisolated nodes")
        self.edge_codes = np.unique(np.minimum(*edges) * self.n + np.maximum(*edges))
        self.rng = np.random.RandomState(seed)

    def sample(self, count):
        accepted, lengths, remaining = [], [], count
        for _ in range(1000):
            source = self.rng.randint(self.n, size=max(2 * remaining, 32))
            target = source.copy()
            length = self.rng.choice([2, 4, 8], size=source.size)
            endpoint = source.copy()
            for step in range(1, 9):
                offset = (self.rng.random_sample(source.size) * self.degree[target]).astype(np.int64)
                target = self.adjacency.indices[self.adjacency.indptr[target] + offset]
                endpoint[length == step] = target[length == step]
            keep = np.flatnonzero(source != endpoint)[:remaining]
            accepted.append(np.stack((source[keep], endpoint[keep])))
            lengths.append(length[keep])
            remaining -= keep.size
            if not remaining:
                break
        if remaining:
            raise RuntimeError("Could not draw nonself walk pairs")
        positive = np.concatenate(accepted, 1)
        forbidden = np.union1d(self.edge_codes, np.minimum(*positive)*self.n + np.maximum(*positive))
        remaining, negative = count, []
        for _ in range(1000):
            pair = self.rng.randint(self.n, size=(2, max(3 * remaining, 32)))
            code = np.minimum(*pair)*self.n + np.maximum(*pair)
            keep = np.flatnonzero((pair[0] != pair[1]) & ~np.isin(code, forbidden))[:remaining]
            negative.append(pair[:, keep])
            remaining -= keep.size
            if not remaining:
                break
        if remaining:
            raise RuntimeError("Could not draw walk negatives")
        return torch.from_numpy(positive), torch.from_numpy(np.concatenate(negative, 1)), np.concatenate(lengths)


def pair_loss(z, positive, negative):
    pos_logits = (z[positive[0]] * z[positive[1]]).sum(-1)
    neg_logits = (z[negative[0]] * z[negative[1]]).sum(-1)
    return (F.binary_cross_entropy_with_logits(pos_logits, torch.ones_like(pos_logits))
            + F.binary_cross_entropy_with_logits(neg_logits, torch.zeros_like(neg_logits))) / 2


def fit_variant(method, graph, seed, dim, epochs, lr, max_edges, device, positions=None,
                log_every=25):
    torch.manual_seed(seed)
    np.random.seed(seed)
    if device.startswith("cuda"):
        torch.cuda.manual_seed_all(seed)
    model = make_variant(method, dim, 500 if positions is None else positions.shape[1]).to(device)
    modules = {"encoder": model}
    if method in WALK:
        # Independent head prevents walk-positive nonedges from sharing edge logits.
        with torch.random.fork_rng(devices=[]):
            head = nn.Linear(dim, dim, bias=False)
            nn.init.eye_(head.weight)
        modules["walk_head"] = head.to(device)
    network = nn.ModuleDict(modules)
    optimizer = torch.optim.Adam(network.parameters(), lr=lr, weight_decay=0)
    edge_sampler = EdgeSampler(graph.edge_index, graph.num_nodes, seed + 7103)
    walk_sampler = WalkSampler(graph, seed + 17011) if method in WALK else None
    budget = min(max_edges, edge_sampler.positive.shape[1])
    edge_count = budget if walk_sampler is None else max(1, budget // 2)
    walk_count = budget - edge_count if walk_sampler else 0
    training_graph = graph.to(device)
    training_positions = positions.to(device) if positions is not None else None
    history = []
    if device.startswith("cuda"):
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    start = time.perf_counter()
    for epoch in range(1, epochs + 1):
        network.train()
        positive, negative = (x.to(device) for x in edge_sampler.sample(edge_count))
        optimizer.zero_grad(set_to_none=True)
        z = model(training_graph) if method == "c_walk" else model(training_graph, training_positions)
        edge_loss = pair_loss(z, positive, negative)
        loss = edge_loss
        record = {"epoch": epoch}
        if walk_sampler:
            wp, wn, _ = walk_sampler.sample(walk_count)
            walk_loss = pair_loss(network["walk_head"](z), wp.to(device), wn.to(device))
            loss = (edge_count * edge_loss + walk_count * walk_loss) / budget
            record["walk_bce"] = float(walk_loss.detach())
        if not torch.isfinite(loss):
            raise FloatingPointError(f"{method}: nonfinite loss at epoch {epoch}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(network.parameters(), 1.0)
        optimizer.step()
        record.update(loss=float(loss.detach()), edge_bce=float(edge_loss.detach()))
        history.append(record)
        if epoch == 1 or epoch % log_every == 0 or epoch == epochs:
            print(f"  {method} epoch={epoch}/{epochs} loss={record['loss']:.6f}", flush=True)
    network.eval()
    with torch.no_grad():
        z = model(training_graph) if method == "c_walk" else model(training_graph, training_positions)
        embedding = z.cpu().numpy()
    if not np.isfinite(embedding).all():
        raise FloatingPointError("Nonfinite embedding")
    elapsed = time.perf_counter() - start
    metadata = {
        "method": method, "encoder_uses_class_labels": False,
        "pretraining": "edge_and_walk_reconstruction" if walk_sampler else "inner_product_edge_reconstruction",
        "checkpoint_selection": "final_fixed_epoch", "epochs": epochs, "lr": lr,
        "trainable_parameters": sum(p.numel() for p in network.parameters()),
        "encoder_parameters": sum(p.numel() for p in model.parameters()),
        "positive_edges_per_epoch": edge_count, "positive_walk_pairs_per_epoch": walk_count,
        "positive_pair_budget": budget, "negative_ratio": 1, "walk_lengths": [2, 4, 8] if walk_sampler else [],
        "walk_weight": walk_count / budget, "position_input_dimension": 0 if positions is None else positions.shape[1],
        "training_seconds": elapsed, "embedding_mean_std": float(embedding.std(0).mean()),
        "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(device) if device.startswith("cuda") else None,
        "history": history,
    }
    state = {key: value.detach().cpu() for key, value in network.state_dict().items()}
    return embedding, metadata, state
