"""Minimal, predeclared deletions from the frozen BC+position-skip model."""
import time
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from models.bc_optimization import SkipLandmarkEncoder
from models.improvements import five_fields, WalkSampler, pair_loss
from training import EdgeSampler

VARIANTS = ("no_gate", "linear_skip", "clean", "shallow_clean", "position_only", "edge_only")


class PositionOnly(nn.Module):
    def __init__(self, original):
        super().__init__()
        self.position_projection = original.position_projection
        self.position_skip = original.position_skip
        # Zero output is a stationary point of dot-product pair losses.
        with torch.random.fork_rng(devices=[]):
            self.position_skip[-1].reset_parameters()

    def forward(self, graph, positions):
        return self.position_skip(self.position_projection(positions))


class Shallow(SkipLandmarkEncoder):
    def forward(self, graph, positions):
        h = self.position_projection(positions)
        x = torch.cat((five_fields(graph, logarithmic=True), h), 1)
        x = F.dropout(F.leaky_relu(self.layers[0](x, graph.edge_index)), p=.3, training=self.training)
        x = F.leaky_relu(self.layers[1](x, graph.edge_index))
        return self.output_mlp(x) + self.position_skip(h)


def make_encoder(variant, landmarks=500, dim=8):
    if variant not in (*VARIANTS, "baseline"):
        raise ValueError(variant)
    model = (Shallow if variant == "shallow_clean" else SkipLandmarkEncoder)(landmarks, dim)
    if variant == "position_only":
        return PositionOnly(model)
    if variant in ("no_gate", "clean", "shallow_clean"):
        model.gates = nn.ModuleList()
    if variant in ("linear_skip", "clean", "shallow_clean"):
        with torch.random.fork_rng(devices=[]):
            model.position_skip = nn.Linear(32, dim)
            nn.init.zeros_(model.position_skip.weight)
            nn.init.zeros_(model.position_skip.bias)
    if variant == "shallow_clean":
        model.layers = nn.ModuleList([model.layers[0], model.layers[2]])
    return model


def fit(variant, graph, positions, seed, checkpoints, device, emit, log_every=50):
    checkpoints = tuple(sorted(set(checkpoints)))
    if not checkpoints or checkpoints[0] < 1:
        raise ValueError("Invalid checkpoints")
    torch.manual_seed(seed)
    np.random.seed(seed)
    if device.startswith("cuda"):
        torch.cuda.manual_seed_all(seed)
    model = make_encoder(variant, positions.shape[1]).to(device)
    use_walk = variant != "edge_only"
    modules = {"encoder": model}
    if use_walk:
        with torch.random.fork_rng(devices=[]):
            head = nn.Linear(8, 8, bias=False)
            nn.init.eye_(head.weight)
        modules["walk_head"] = head.to(device)
    network = nn.ModuleDict(modules)
    optimizer = torch.optim.Adam(network.parameters(), lr=.002, weight_decay=0)
    edges = EdgeSampler(graph.edge_index, graph.num_nodes, seed + 7103)
    walks = WalkSampler(graph, seed + 17011) if use_walk else None
    budget = min(50000, edges.positive.shape[1])
    if budget < 2:
        raise ValueError("Need at least two edges")
    edge_count = max(1, budget // 2) if use_walk else budget
    walk_count = budget - edge_count
    g, p = graph.to(device), positions.to(device)
    history = []
    if device.startswith("cuda"):
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    start, paused = time.perf_counter(), 0.
    for epoch in range(1, checkpoints[-1] + 1):
        network.train()
        positive, negative = (t.to(device) for t in edges.sample(edge_count))
        optimizer.zero_grad(set_to_none=True)
        z = model(g, p)
        edge_loss = pair_loss(z, positive, negative)
        loss = edge_loss
        walk_loss = None
        if use_walk:
            wp, wn, _ = walks.sample(walk_count)
            walk_loss = pair_loss(network["walk_head"](z), wp.to(device), wn.to(device))
            loss = (edge_count * edge_loss + walk_count * walk_loss) / budget
        if not torch.isfinite(loss):
            raise FloatingPointError(f"{variant}: nonfinite loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(network.parameters(), 1.)
        optimizer.step()
        record = {"epoch": epoch, "loss": float(loss.detach()), "edge_bce": float(edge_loss.detach())}
        if use_walk:
            record["walk_bce"] = float(walk_loss.detach())
        history.append(record)
        if epoch == 1 or epoch % log_every == 0 or epoch in checkpoints:
            print(f"  {variant} epoch={epoch}/{checkpoints[-1]} loss={record['loss']:.6f}", flush=True)
        if epoch in checkpoints:
            network.eval()
            with torch.no_grad():
                z = model(g, p).cpu().numpy()
            if not np.isfinite(z).all():
                raise FloatingPointError("Nonfinite embedding")
            details = {"variant": variant, "epochs": epoch, "planned_final_epoch": checkpoints[-1],
                       "encoder_uses_class_labels": False, "dimension": 8, "landmarks": positions.shape[1],
                       "positive_pair_budget": budget, "positive_edges_per_epoch": edge_count,
                       "positive_walk_pairs_per_epoch": walk_count, "negative_ratio": 1,
                       "lr": .002, "weight_decay": 0, "clipnorm": 1.,
                       "pretraining": "edge_and_walk_reconstruction" if use_walk else "edge_reconstruction",
                       "trainable_parameters": sum(t.numel() for t in network.parameters()),
                       "encoder_parameters": sum(t.numel() for t in model.parameters()),
                       "position_only_nonzero_initialization": variant == "position_only",
                       "training_seconds": time.perf_counter() - start - paused,
                       "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(device)
                       if device.startswith("cuda") else None, "history": list(history)}
            state = {k: t.detach().cpu().clone() for k, t in network.state_dict().items()}
            pause, rng = time.perf_counter(), np.random.get_state()
            try:
                with torch.random.fork_rng(devices=[torch.cuda.current_device()] if device.startswith("cuda") else []):
                    emit(epoch, z, details, state)
            finally:
                np.random.set_state(rng)
            paused += time.perf_counter() - pause
