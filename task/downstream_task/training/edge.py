"""Label-free edge reconstruction and separate frozen-embedding probes."""
import time
import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn.functional as F

from models import make_model


class EdgeSampler:
    def __init__(self, edge_index, num_nodes, seed):
        edges = edge_index.cpu().numpy()
        self.positive = edges[:, edges[0] < edges[1]]
        self.n = num_nodes
        self.existing = np.unique(self.positive[0] * num_nodes + self.positive[1])
        self.rng = np.random.RandomState(seed)
        if len(self.existing) == num_nodes * (num_nodes - 1) // 2:
            raise ValueError("Cannot sample non-edges from a complete graph")

    def sample(self, max_edges):
        count = min(max_edges, self.positive.shape[1])
        chosen = self.rng.choice(self.positive.shape[1], count, replace=False)
        positives = self.positive[:, chosen]
        negatives = []
        remaining = count
        for _ in range(1000):
            endpoints = self.rng.randint(self.n, size=(2, max(remaining * 3, 32)))
            lo, hi = np.minimum(*endpoints), np.maximum(*endpoints)
            keep = (lo != hi) & ~np.isin(lo * self.n + hi, self.existing)
            accepted = np.stack((lo[keep], hi[keep]))[:, :remaining]
            negatives.append(accepted)
            remaining -= accepted.shape[1]
            if remaining == 0:
                break
        if remaining:
            raise RuntimeError("Negative sampling did not converge")
        return torch.from_numpy(positives), torch.from_numpy(np.concatenate(negatives, axis=1))


def fit_encoder(method, graph, seed, dim, epochs, lr, max_edges, device, log_every=25):
    """No labels or split masks are accepted by this function.

    All observed edges may be used: this is transductive NODE classification,
    not held-out-edge prediction. Fixed epochs, no label-based model selection.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    if device.startswith("cuda"):
        torch.cuda.manual_seed_all(seed)
    model = make_model(method, graph, dim).to(device)
    training_graph = graph.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=0)
    sampler = EdgeSampler(graph.edge_index, graph.num_nodes, seed + 7103)
    history = []
    start = time.perf_counter()
    for epoch in range(1, epochs + 1):
        model.train()
        positive, negative = (e.to(device) for e in sampler.sample(max_edges))
        optimizer.zero_grad(set_to_none=True)
        embedding = model(training_graph)
        pos_logits = (embedding[positive[0]] * embedding[positive[1]]).sum(-1)
        neg_logits = (embedding[negative[0]] * embedding[negative[1]]).sum(-1)
        loss = (F.binary_cross_entropy_with_logits(pos_logits, torch.ones_like(pos_logits))
                + F.binary_cross_entropy_with_logits(neg_logits, torch.zeros_like(neg_logits))) / 2
        if not torch.isfinite(loss):
            raise FloatingPointError(f"{method}: nonfinite loss at epoch {epoch}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        history.append({"epoch": epoch, "loss": float(loss.detach())})
        if epoch == 1 or epoch % log_every == 0 or epoch == epochs:
            print(f"  {method} epoch={epoch}/{epochs} edge_bce={history[-1]['loss']:.6f}", flush=True)
    model.eval()
    with torch.no_grad():
        embedding = model(training_graph).cpu().numpy()
    if not np.isfinite(embedding).all():
        raise FloatingPointError(f"{method}: nonfinite frozen embedding")
    state = {key: value.detach().cpu() for key, value in model.state_dict().items()}
    meta = {
        "method": method, "training_seconds": time.perf_counter() - start,
        "trainable_parameters": sum(p.numel() for p in model.parameters()),
        "encoder_uses_class_labels": False, "pretraining": "inner_product_edge_reconstruction",
        "checkpoint_selection": "final_fixed_epoch", "epochs": epochs, "lr": lr,
        "positive_edges_per_epoch": min(max_edges, sampler.positive.shape[1]),
        "negative_ratio": 1, "embedding_mean_std": float(embedding.std(axis=0).mean()),
        "history": history,
    }
    if method == "ours":
        meta.update({"architecture": "legacy_GraphSAGE_SimpleScale", "graph_layers": 3,
                     "scale_branches": 2, "dropout_sites": 2, "input_fields": 5})
    elif method == "ours_uniform3":
        meta.update({"architecture": "GraphSAGE_UniformScale", "graph_layers": 3,
                     "scale_branches": 3, "dropout_sites": 3, "dropout_p": 0.3,
                     "input_fields": 5, "configuration": "configs/depth_dropout.yaml"})
    return embedding, meta, state

