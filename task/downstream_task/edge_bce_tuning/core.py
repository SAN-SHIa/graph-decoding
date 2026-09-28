"""Fixed BC+position-skip encoder trained exclusively with edge BCE."""
import time
import numpy as np
import torch
from torch import nn
from models.bc_optimization import SkipLandmarkEncoder
from models.improvements import pair_loss
from training import EdgeSampler

LEARNING_RATES = {"edge_lr001": .001, "edge_lr002": .002, "edge_lr004": .004}
VARIANTS = tuple(LEARNING_RATES)


def make_encoder(variant, landmarks=500, dim=8):
    if variant not in VARIANTS:
        raise ValueError(variant)
    return SkipLandmarkEncoder(landmarks, dim)


def fit(variant, graph, positions, seed, checkpoints, device, emit, log_every=50):
    checkpoints = tuple(sorted(set(checkpoints)))
    if not checkpoints or checkpoints[0] < 1:
        raise ValueError("Invalid checkpoints")
    torch.manual_seed(seed)
    np.random.seed(seed)
    if device.startswith("cuda"):
        torch.cuda.manual_seed_all(seed)
    model = make_encoder(variant, positions.shape[1]).to(device)
    network = nn.ModuleDict({"encoder": model})
    optimizer = torch.optim.Adam(network.parameters(), lr=LEARNING_RATES[variant], weight_decay=0)
    edges = EdgeSampler(graph.edge_index, graph.num_nodes, seed + 7103)
    budget = min(50000, edges.positive.shape[1])
    if budget < 2:
        raise ValueError("Need at least two edges")
    edge_count = budget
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
        if not torch.isfinite(loss):
            raise FloatingPointError(f"{variant}: nonfinite loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(network.parameters(), 1.)
        optimizer.step()
        record = {"epoch": epoch, "loss": float(loss.detach()), "edge_bce": float(edge_loss.detach())}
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
                       "positive_walk_pairs_per_epoch": 0, "negative_ratio": 1,
                       "lr": LEARNING_RATES[variant], "weight_decay": 0, "clipnorm": 1.,
                       "pretraining": "edge_reconstruction",
                       "trainable_parameters": sum(t.numel() for t in network.parameters()),
                       "encoder_parameters": sum(t.numel() for t in model.parameters()),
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
