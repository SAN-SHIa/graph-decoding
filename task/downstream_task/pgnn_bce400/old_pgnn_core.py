"""Official P-GNN encoder adapted to the existing label-free protocol.

See PLAN.md: native K-dimensional output is kept; 8D is a named adaptation.
"""
from collections import deque
import hashlib
import importlib.util
from pathlib import Path
import time
from types import SimpleNamespace

import numpy as np
import scipy.sparse as sp
import torch
from torch import nn
import torch.nn.functional as F

from models.improvements import five_fields, WalkSampler, pair_loss
from training import EdgeSampler

REFERENCE = Path(__file__).resolve().parents[1] / "pgnn_reference"
COMMIT = "74a7d3ed4af435d74dccc7bb8751d3f1789c5bce"
VARIANTS = ("pgnn_native_edge", "pgnn_native_bc", "pgnn_8d_bc")


def reference_module(name):
    spec = importlib.util.spec_from_file_location("pgnn_official_" + name, REFERENCE / (name + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


official_model = reference_module("model")
official_utils = reference_module("utils")


def sample_anchor_sets(n, seed):
    if n < 2:
        raise ValueError("P-GNN requires at least two nodes")
    previous = np.random.get_state()
    try:
        np.random.seed(seed)
        return official_utils.get_random_anchorset(n, c=1)
    finally:
        np.random.set_state(previous)


def anchor_distances(graph, anchors):
    """Exact multi-source BFS; FIFO source order reproduces torch.max ties.

    All sources enter the queue in anchor-set order. Breadth-first traversal
    visits shorter paths first and, within a distance, earlier sources first.
    Space O(NK+E), not O(N²). Connectedness is required by our data protocol.
    """
    n = graph.num_nodes
    edge = graph.edge_index.cpu().numpy()
    adj = sp.csr_matrix((np.ones(edge.shape[1]), edge), shape=(n, n))
    weights = np.empty((n, len(anchors)), dtype=np.float32)
    closest = np.empty((n, len(anchors)), dtype=np.int64)
    for col, sources in enumerate(anchors):
        distances = np.full(n, -1, dtype=np.int64)
        owner = np.full(n, -1, dtype=np.int64)
        queue = deque(int(v) for v in sources)
        distances[sources] = 0
        owner[sources] = sources
        while queue:
            u = queue.popleft()
            for v in adj.indices[adj.indptr[u]:adj.indptr[u + 1]]:
                if distances[v] == -1:
                    distances[v] = distances[u] + 1
                    owner[v] = owner[u]
                    queue.append(int(v))
        if (distances < 0).any():
            raise ValueError("Disconnected graph or empty anchor set")
        weights[:, col] = 1.0 / (distances + 1)
        closest[:, col] = owner
    return torch.from_numpy(weights), torch.from_numpy(closest)


def prepare_anchors(graph, seed):
    start = time.perf_counter()
    anchors = sample_anchor_sets(graph.num_nodes, seed)
    weights, closest = anchor_distances(graph, anchors)
    digest = hashlib.sha256(weights.numpy().tobytes() + closest.numpy().tobytes()).hexdigest()
    meta = {"official_commit": COMMIT, "anchor_sets": [a.tolist() for a in anchors],
            "anchor_count": len(anchors), "c": 1, "resample_each_epoch": False,
            "distance": "exact_unweighted_shortest_path", "weight": "1/(1+distance)",
            "ties": "first_in_anchor_set_order", "cache_sha256": digest,
            "preprocessing_seconds": time.perf_counter() - start}
    return weights, closest, meta


class Encoder(nn.Module):
    def __init__(self, variant, anchor_count):
        super().__init__()
        if variant not in VARIANTS:
            raise ValueError(variant)
        self.backbone = official_model.PGNN(
            input_dim=5, feature_dim=32, hidden_dim=32, output_dim=32,
            feature_pre=True, layer_num=2, dropout=True)
        self.dimension = 8 if variant == "pgnn_8d_bc" else anchor_count
        self.adapter = None
        if variant == "pgnn_8d_bc":
            # Same backbone initialization and dropout stream as native P-GNN.
            with torch.random.fork_rng(devices=[]):
                self.adapter = nn.Linear(anchor_count, 8)

    def forward(self, features, weights, closest):
        z = self.backbone(SimpleNamespace(x=features, dists_max=weights, dists_argmax=closest))
        return z if self.adapter is None else F.normalize(self.adapter(z), p=2, dim=-1)


def fit(variant, graph, weights, closest, seed, checkpoints, lr, max_pairs, device, emit, log_every=25):
    checkpoints = tuple(sorted(set(checkpoints)))
    if not checkpoints or checkpoints[0] < 1 or max_pairs < 2:
        raise ValueError("Invalid training budget")
    torch.manual_seed(seed)
    np.random.seed(seed)
    if device.startswith("cuda"):
        torch.cuda.manual_seed_all(seed)
        torch.cuda.reset_peak_memory_stats(device)
    model = Encoder(variant, weights.shape[1]).to(device)
    use_walk = variant != "pgnn_native_edge"
    modules = {"encoder": model}
    if use_walk:
        with torch.random.fork_rng(devices=[]):
            head = nn.Linear(model.dimension, model.dimension, bias=False)
            nn.init.eye_(head.weight)
        modules["walk_head"] = head.to(device)
    network = nn.ModuleDict(modules)
    optimizer = torch.optim.Adam(network.parameters(), lr=lr, weight_decay=0)
    edge_sampler = EdgeSampler(graph.edge_index, graph.num_nodes, seed + 7103)
    walk_sampler = WalkSampler(graph, seed + 17011) if use_walk else None
    budget = min(max_pairs, edge_sampler.positive.shape[1])
    edge_count = max(1, budget // 2) if use_walk else budget
    walk_count = budget - edge_count
    features = five_fields(graph, logarithmic=True).to(device)
    weights, closest = weights.to(device), closest.to(device)
    history = []
    if device.startswith("cuda"):
        torch.cuda.synchronize(device)
    start, snapshot_seconds = time.perf_counter(), 0.0
    for epoch in range(1, checkpoints[-1] + 1):
        network.train()
        positive, negative = (a.to(device) for a in edge_sampler.sample(edge_count))
        optimizer.zero_grad(set_to_none=True)
        z = model(features, weights, closest)
        edge_loss = pair_loss(z, positive, negative)
        loss = edge_loss
        walk_loss = None
        if use_walk:
            wp, wn, _ = walk_sampler.sample(walk_count)
            walk_loss = pair_loss(network["walk_head"](z), wp.to(device), wn.to(device))
            loss = (edge_count * edge_loss + walk_count * walk_loss) / budget
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Nonfinite {variant} loss at epoch {epoch}")
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(network.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        record = {"epoch": epoch, "loss": float(loss.detach()), "edge_bce": float(edge_loss.detach()),
                  "gradient_norm_before_clip": float(norm)}
        if walk_loss is not None:
            record["walk_bce"] = float(walk_loss.detach())
        history.append(record)
        if epoch == 1 or epoch % log_every == 0 or epoch in checkpoints:
            print(f"  {variant} epoch={epoch}/{checkpoints[-1]} loss={record['loss']:.6f}", flush=True)
        if epoch in checkpoints:
            network.eval()
            with torch.no_grad():
                embedding = model(features, weights, closest).cpu().numpy()
            if not np.isfinite(embedding).all():
                raise FloatingPointError("Nonfinite embedding")
            details = {"variant": variant, "epochs": epoch, "planned_final_epoch": checkpoints[-1],
                       "encoder_uses_class_labels": False, "input_fields": 5,
                       "official_commit": COMMIT, "dimension": model.dimension,
                       "native_dimension": weights.shape[1], "adapter_8d": model.adapter is not None,
                       "output_row_l2_normalized": True, "layers": 2, "hidden_dimension": 32,
                       "dropout": 0.5, "lr": lr, "weight_decay": 0, "clipnorm": 1,
                       "positive_pair_budget": budget, "positive_edges_per_epoch": edge_count,
                       "positive_walk_pairs_per_epoch": walk_count, "negative_ratio": 1,
                       "walk_lengths": [2, 4, 8] if use_walk else [],
                       "checkpoint_selection": "fixed_epoch_not_label_selected",
                       "pretraining": "edge_and_walk_reconstruction" if use_walk else "edge_reconstruction",
                       "trainable_parameters": sum(p.numel() for p in network.parameters()),
                       "encoder_parameters": sum(p.numel() for p in model.parameters()),
                       "training_seconds": time.perf_counter() - start - snapshot_seconds,
                       "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(device)
                       if device.startswith("cuda") else None, "history": list(history)}
            state = {k: v.detach().cpu().clone() for k, v in network.state_dict().items()}
            pause, numpy_state = time.perf_counter(), np.random.get_state()
            try:
                with torch.random.fork_rng(devices=[torch.cuda.current_device()] if device.startswith("cuda") else []):
                    emit(epoch, embedding, details, state)
            finally:
                np.random.set_state(numpy_state)
            snapshot_seconds += time.perf_counter() - pause
