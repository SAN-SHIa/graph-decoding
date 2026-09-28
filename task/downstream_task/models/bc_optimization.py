"""Fixed B+C optimization ablations; no node labels or masks enter training."""
import time

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from models.improvements import LandmarkEncoder, WalkSampler, pair_loss
from training import EdgeSampler

VARIANTS = ("bc", "bc_skip", "bc_reconstruct", "bc_vcreg", "bc_skip_reconstruct",
            "control_skip_reconstruct", "control_mlp_reconstruct")
SKIP = {"bc_skip", "bc_skip_reconstruct", "control_skip_reconstruct"}
RECONSTRUCT = {"bc_reconstruct", "bc_skip_reconstruct", "control_skip_reconstruct",
               "control_mlp_reconstruct"}
CONTROLS = {"control_skip_reconstruct", "control_mlp_reconstruct"}


class SkipLandmarkEncoder(LandmarkEncoder):
    def __init__(self, landmarks, dim=8, scaled=True):
        super().__init__(landmarks, dim, scaled=scaled)
        with torch.random.fork_rng(devices=[]):
            self.position_skip = nn.Sequential(nn.Linear(32, 32), nn.LeakyReLU(), nn.Linear(32, dim))
            nn.init.zeros_(self.position_skip[-1].weight)
            nn.init.zeros_(self.position_skip[-1].bias)

    def forward(self, graph, positions):
        # Re-evaluating the deterministic projection preserves the original
        # backbone's operations/RNG exactly, and shares its parameters.
        return super().forward(graph, positions) + self.position_skip(self.position_projection(positions))


def make_encoder(variant, landmarks=500, dim=8):
    if variant not in VARIANTS:
        raise ValueError(variant)
    if variant in SKIP:
        return SkipLandmarkEncoder(landmarks, dim, scaled=variant not in CONTROLS)
    return LandmarkEncoder(landmarks, dim, scaled=variant not in CONTROLS,
                           graph_layers=variant != "control_mlp_reconstruct")


def variance_covariance(z):
    centered = z - z.mean(0)
    covariance = centered.T @ centered / (z.shape[0] - 1)
    std = torch.sqrt(covariance.diagonal() + 1e-4)
    variance_loss = F.relu(1 - std).mean()
    offdiagonal = covariance - torch.diag_embed(covariance.diagonal())
    covariance_loss = offdiagonal.square().sum() / z.shape[1]
    return variance_loss, covariance_loss


def embedding_diagnostics(embedding):
    z = embedding.astype(np.float64)
    eigenvalues = np.linalg.svd(z - z.mean(0), compute_uv=False) ** 2
    fractions = eigenvalues / max(float(eigenvalues.sum()), 1e-30)
    positive = fractions[fractions > 0]
    return {"centered_variance_fractions": fractions.tolist(),
            "effective_rank": float(np.exp(-(positive * np.log(positive)).sum())),
            "mean_coordinate_std": float(z.std(0).mean()),
            "mean_node_norm": float(np.linalg.norm(z, axis=1).mean())}


def fit_trajectory(variant, graph, positions, seed, dim, checkpoints, lr, max_edges, device,
                   emit, log_every=50):
    """emit(epoch, embedding, metadata, state) receives fixed snapshots only.

    Snapshot evaluation has no random operations and must not change the training
    RNG; the regression test checks equality with the original BC trainer.
    """
    checkpoints = tuple(sorted(set(checkpoints)))
    if not checkpoints or checkpoints[0] < 1 or max_edges < 2:
        raise ValueError("Positive checkpoints and pair budget >= 2 are required")
    if graph.num_nodes < 2 or positions.shape[0] != graph.num_nodes:
        raise ValueError("Invalid graph / positional dimensions")
    torch.manual_seed(seed)
    np.random.seed(seed)
    if device.startswith("cuda"):
        torch.cuda.manual_seed_all(seed)
    model = make_encoder(variant, positions.shape[1], dim).to(device)
    with torch.random.fork_rng(devices=[]):
        walk_head = nn.Linear(dim, dim, bias=False)
        nn.init.eye_(walk_head.weight)
    modules = {"encoder": model, "walk_head": walk_head.to(device)}
    if variant in RECONSTRUCT:
        with torch.random.fork_rng(devices=[]):
            reconstruction_head = nn.Linear(dim, positions.shape[1])
        modules["reconstruction_head"] = reconstruction_head.to(device)
    network = nn.ModuleDict(modules)
    optimizer = torch.optim.Adam(network.parameters(), lr=lr, weight_decay=0)
    edge_sampler = EdgeSampler(graph.edge_index, graph.num_nodes, seed + 7103)
    walk_sampler = WalkSampler(graph, seed + 17011)
    node_rng = np.random.RandomState(seed + 23003)
    budget = min(max_edges, edge_sampler.positive.shape[1])
    edge_count = max(1, budget // 2)
    walk_count = budget - edge_count
    if walk_count < 1:
        raise ValueError("The graph must have at least two undirected edges")
    node_count = min(2048, graph.num_nodes) if variant in RECONSTRUCT else 0
    training_graph = graph.to(device)
    training_positions = positions.to(device)
    history = []
    if device.startswith("cuda"):
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    start = time.perf_counter()
    snapshot_seconds = 0.0
    for epoch in range(1, checkpoints[-1] + 1):
        network.train()
        positive, negative = (x.to(device) for x in edge_sampler.sample(edge_count))
        optimizer.zero_grad(set_to_none=True)
        z = model(training_graph, training_positions)
        edge_loss = pair_loss(z, positive, negative)
        wp, wn, _ = walk_sampler.sample(walk_count)
        walk_loss = pair_loss(network["walk_head"](z), wp.to(device), wn.to(device))
        reconstruction_loss = variance_loss = covariance_loss = None
        # Keep operation ordering identical to round1 for exact BC replay.
        loss = (edge_count * edge_loss + walk_count * walk_loss) / budget
        if variant in RECONSTRUCT:
            nodes = torch.from_numpy(node_rng.choice(graph.num_nodes, node_count, replace=False)).to(device)
            reconstruction_loss = F.mse_loss(network["reconstruction_head"](z[nodes]), training_positions[nodes])
            loss = loss + 0.1 * reconstruction_loss
        if variant == "bc_vcreg":
            variance_loss, covariance_loss = variance_covariance(z)
            loss = loss + 0.05 * (variance_loss + covariance_loss)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"{variant}: nonfinite loss at epoch {epoch}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(network.parameters(), 1.0)
        optimizer.step()
        record = {"epoch": epoch, "loss": float(loss.detach()),
                  "edge_bce": float(edge_loss.detach()), "walk_bce": float(walk_loss.detach())}
        if reconstruction_loss is not None:
            record["distance_reconstruction_mse"] = float(reconstruction_loss.detach())
        if variance_loss is not None:
            record.update(variance_penalty=float(variance_loss.detach()),
                          covariance_penalty=float(covariance_loss.detach()))
        history.append(record)
        if epoch == 1 or epoch % log_every == 0 or epoch in checkpoints:
            print(f"  {variant} epoch={epoch}/{checkpoints[-1]} loss={record['loss']:.6f}", flush=True)
        if epoch in checkpoints:
            network.eval()
            with torch.no_grad():
                embedding = model(training_graph, training_positions).cpu().numpy()
            if not np.isfinite(embedding).all():
                raise FloatingPointError("Nonfinite frozen embedding")
            elapsed = time.perf_counter() - start - snapshot_seconds
            metadata = {
                "variant": variant, "encoder_uses_class_labels": False,
                "pretraining": "edge_and_walk_reconstruction",
                "checkpoint_selection": "fixed_epoch_not_label_selected", "epochs": epoch,
                "planned_final_epoch": checkpoints[-1], "lr": lr,
                "trainable_parameters": sum(p.numel() for p in network.parameters()),
                "encoder_parameters": sum(p.numel() for p in model.parameters()),
                "positive_edges_per_epoch": edge_count, "positive_walk_pairs_per_epoch": walk_count,
                "positive_pair_budget": budget, "negative_ratio": 1, "walk_lengths": [2, 4, 8],
                "position_input_dimension": positions.shape[1], "position_skip": variant in SKIP,
                "structure_scaling": variant not in CONTROLS,
                "distance_reconstruction_weight": 0.1 if variant in RECONSTRUCT else 0.0,
                "distance_reconstruction_nodes_per_epoch": node_count,
                "variance_covariance_weight": 0.05 if variant == "bc_vcreg" else 0.0,
                "training_seconds": elapsed, "history": list(history),
                "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(device)
                if device.startswith("cuda") else None,
                "embedding_diagnostics": embedding_diagnostics(embedding),
            }
            state = {key: value.detach().cpu().clone() for key, value in network.state_dict().items()}
            pause = time.perf_counter()
            # Save/linear evaluation should not alter a continuing trajectory.
            numpy_state = np.random.get_state()
            try:
                with torch.random.fork_rng(devices=[torch.cuda.current_device()] if device.startswith("cuda") else []):
                    emit(epoch, embedding, metadata, state)
            finally:
                np.random.set_state(numpy_state)
            snapshot_seconds += time.perf_counter() - pause
