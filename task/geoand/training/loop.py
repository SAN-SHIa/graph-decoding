import time
import csv
import json
from pathlib import Path
import numpy as np
import tqdm
import torch
import torch.optim as optim
from torch_geometric.data import Data
from scipy.linalg import orthogonal_procrustes
from geoand.evaluation.metrics import dG
from geoand.runtime import logging as rtlog
from geoand.runtime.env import resolve_device, seed_everything
from geoand.models import GraphSAGE_SimpleScale, GraphSAGE_UniformScale, PositionMLP, BCSkip, PGNNEncoder
from geoand.models.pgnn import anchor_features
from geoand.training.features import landmark_features
from geoand.training.data import calculate_average_degree
from geoand.training.recovery import run_recovery_training

def run_position_training(n, x, train_ind, edge_index, tag, training_cfg, seed, device,
                          landmarks, history_path, run_stats, return_all_scales,
                          architecture="position_mlp", density=None, A=None):
    """Same dG supervision/evaluation as legacy training; only the encoder changes."""
    device = resolve_device(device)
    epochs = int(training_cfg.get("epochs", 100))
    if epochs < 1:
        raise ValueError("training.epochs must be at least 1")
    if np.asarray(x).shape != (n, 2) or not 0 < len(train_ind) <= n:
        raise ValueError("Expected N×2 coordinate targets and a nonempty training subset")
    positions, metadata = landmark_features(edge_index, n, landmarks, seed)
    seed_everything(seed)
    if architecture == "position_mlp":
        net = PositionMLP(positions.shape[1], output_dim=2).to(device)
        data = Data(x=positions.to(device))
    elif architecture in ("bc_skip", "bc_skip_main", "bc_skip_bypass"):
        if density is None or density.shape != (n, 3) or A is None:
            raise ValueError("bc_skip needs the original graph and N×3 structural fields")
        ablation = {"bc_skip": None, "bc_skip_main": "main_only", "bc_skip_bypass": "skip_only"}[architecture]
        net = BCSkip(positions.shape[1], output_dim=2, ablation=ablation).to(device)
        base = torch.tensor([int(calculate_average_degree(A)), n], dtype=torch.float32).repeat(n, 1)
        data = Data(x=torch.cat((base, density.detach().cpu()), 1).to(device),
                    edge_index=edge_index.to(device), positions=positions.to(device))
    else:
        raise ValueError(f"Unknown landmark architecture: {architecture}")
    name = type(net).__name__
    targets = torch.as_tensor(x, dtype=torch.float32, device=device)
    indices = train_ind.to(device)
    optimizer = optim.Adam(net.parameters(), lr=float(training_cfg.get("lr", .002)))
    rtlog.logger.info(f"{name}: landmarks={positions.shape[1]}, output=2, loss=dG, "
                f"gates={net.num_scale_branches}, dropout_sites={net.num_dropout_sites}; "
                "topology-derived inputs, training-node coordinates as supervision; no edge/walk loss")
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    start = time.perf_counter()
    history = []
    net.train()
    for epoch in tqdm.trange(epochs, desc=f"{name}_{tag}_dG"):
        rec = net(data)
        loss = dG(targets[indices], rec[indices])
        if not torch.isfinite(loss):
            raise FloatingPointError(f"{name}: nonfinite dG")
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        history.append((epoch + 1, float(loss.detach())))
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    if run_stats is not None:
        run_stats.update(num_parameters=sum(p.numel() for p in net.parameters()),
                         train_seconds=time.perf_counter() - start,
                         num_scale_branches=net.num_scale_branches, num_dropout_sites=net.num_dropout_sites, landmarks=positions.shape[1],
                         position_preprocessing_seconds=metadata["preprocessing_seconds"])
    net.eval()
    with torch.no_grad():
        rec, scales = net(data, return_scales=True)
        rec_np = rec.cpu().numpy()
        scales_np = [scale.cpu().numpy() for scale in scales]
    R, _ = orthogonal_procrustes(x, rec_np)
    aligned = rec_np @ R.T
    score = float(dG(torch.as_tensor(x, dtype=torch.float32), torch.as_tensor(aligned, dtype=torch.float32)))
    if history_path is not None:
        path = Path(history_path)
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["epoch", "train_dG"])
            writer.writerows(history)
        path.with_suffix(".json").write_text(json.dumps({**metadata, "architecture": architecture,
                                                       "loss": "dG", "output_dim": 2,
                                                       "structural_preprocessing": "geoand/main.py graph feature pipeline" if architecture in ("bc_skip", "bc_skip_main") else None,
                                                       "message_edges": "original edge_index unchanged" if architecture in ("bc_skip", "bc_skip_main") else None}, indent=2), encoding="utf-8")
        torch.save({"model_state_dict": {k: v.detach().cpu() for k, v in net.state_dict().items()},
                    "architecture": architecture, "landmarks": positions.shape[1], "output_dim": 2, "seed": seed}, path.with_suffix(".pt"))
        np.savez_compressed(path.with_suffix(".npz"), positions=positions.numpy(),
                            landmark_nodes=np.array(metadata["landmark_nodes"]),
                            reconstruction=rec_np, aligned=aligned, train_indices=indices.cpu().numpy(),
                            **({"structural_input": data.x.cpu().numpy(), "edge_index": data.edge_index.cpu().numpy()}
                               if architecture in ("bc_skip", "bc_skip_main") else {}))
    rtlog.logger.info(f"{name}_{tag} completed: dG={score:.6f}")
    if return_all_scales:
        return aligned, score, scales_np
    return aligned, score, scales_np[0] if scales_np else None, scales_np[1] if len(scales_np) > 1 else None

def run_pgnn_training(n, x, train_ind, edge_index, tag, training_cfg, seed, device,
                      history_path, run_stats, return_all_scales, density=None, A=None,
                      pgnn_input="structural"):
    """Official two-layer P-GNN encoder under the same dG supervision as the SAGE runs.

    Anchor sets (official get_random_anchorset, c=1, sampled once per graph and
    seed) replace landmark identities; each node aggregates its nearest member
    of every anchor set, weighted by 1/(1+hops). pgnn_input selects the
    first-layer input: "structural" uses the same fields as BCSkip (log1p
    global counts plus the three standardized structural statistics);
    "ones" is the official feature-free treatment (email dataset /
    --rm_feature mode): a single all-ones column, so anchor distances are
    the only node-level signal.
    """
    device = resolve_device(device)
    epochs = int(training_cfg.get("epochs", 100))
    if epochs < 1:
        raise ValueError("training.epochs must be at least 1")
    if np.asarray(x).shape != (n, 2) or not 0 < len(train_ind) <= n:
        raise ValueError("Expected N×2 coordinate targets and a nonempty training subset")
    if pgnn_input == "structural":
        if density is None or density.shape != (n, 3) or A is None:
            raise ValueError("pgnn needs the original graph and N×3 structural fields")
        base = torch.tensor([int(calculate_average_degree(A)), n], dtype=torch.float32).repeat(n, 1)
        fields = torch.cat((torch.log1p(base), density.detach().cpu()), 1)
    elif pgnn_input == "ones":
        fields = torch.ones((n, 1))
    else:
        raise ValueError(f"Unknown pgnn_input: {pgnn_input!r}")
    dists_max, dists_argmax, metadata = anchor_features(edge_index, n, seed)
    seed_everything(seed)
    net = PGNNEncoder(dists_max.shape[1], output_dim=2, input_dim=fields.shape[1]).to(device)
    data = Data(x=fields.to(device), dists_max=dists_max.to(device), dists_argmax=dists_argmax.to(device))
    name = type(net).__name__
    targets = torch.as_tensor(x, dtype=torch.float32, device=device)
    indices = train_ind.to(device)
    optimizer = optim.Adam(net.parameters(), lr=float(training_cfg.get("lr", .002)))
    rtlog.logger.info(f"{name}: anchor_sets={dists_max.shape[1]}, output=2, loss=dG, dropout=0.5, "
                f"input={pgnn_input} ({fields.shape[1]} column{'s' if fields.shape[1] > 1 else ''}); "
                f"official ICML 2019 P-GNN backbone (commit {metadata['official_commit'][:7]}) plus "
                "Linear(anchor_sets, 2) head; training-node coordinates as supervision; no edge/walk loss")
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    start = time.perf_counter()
    history = []
    net.train()
    for epoch in tqdm.trange(epochs, desc=f"{name}_{tag}_dG"):
        rec = net(data)
        loss = dG(targets[indices], rec[indices])
        if not torch.isfinite(loss):
            raise FloatingPointError(f"{name}: nonfinite dG")
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        history.append((epoch + 1, float(loss.detach())))
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    if run_stats is not None:
        run_stats.update(num_parameters=sum(p.numel() for p in net.parameters()),
                         train_seconds=time.perf_counter() - start,
                         num_scale_branches=net.num_scale_branches, num_dropout_sites=net.num_dropout_sites,
                         anchor_sets=dists_max.shape[1],
                         anchor_preprocessing_seconds=metadata["preprocessing_seconds"])
    net.eval()
    with torch.no_grad():
        rec, scales = net(data, return_scales=True)
        rec_np = rec.cpu().numpy()
    R, _ = orthogonal_procrustes(x, rec_np)
    aligned = rec_np @ R.T
    score = float(dG(torch.as_tensor(x, dtype=torch.float32), torch.as_tensor(aligned, dtype=torch.float32)))
    if history_path is not None:
        path = Path(history_path)
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["epoch", "train_dG"])
            writer.writerows(history)
        path.with_suffix(".json").write_text(json.dumps({**metadata, "architecture": "pgnn",
                                                       "loss": "dG", "output_dim": 2, "pgnn_input": pgnn_input,
                                                       "head": "Linear(anchor_count, 2) after the official row-L2-normalized position output",
                                                       "input_fields": ("2 log1p global counts + 3 standardized structural statistics"
                                                                        if pgnn_input == "structural" else
                                                                        "single all-ones column (official email/--rm_feature feature-free treatment)"),
                                                       "message_passing": "nearest anchor-set member per set, weight 1/(1+hops)"}, indent=2), encoding="utf-8")
        torch.save({"model_state_dict": {k: v.detach().cpu() for k, v in net.state_dict().items()},
                    "architecture": "pgnn", "anchor_sets": dists_max.shape[1], "output_dim": 2,
                    "pgnn_input": pgnn_input, "seed": seed}, path.with_suffix(".pt"))
        np.savez_compressed(path.with_suffix(".npz"), input_fields=fields.numpy(),
                            dists_max=dists_max.numpy(), dists_argmax=dists_argmax.numpy(),
                            reconstruction=rec_np, aligned=aligned, train_indices=indices.cpu().numpy())
    rtlog.logger.info(f"{name}_{tag} completed: dG={score:.6f}")
    if return_all_scales:
        return aligned, score, scales
    return aligned, score, scales[0] if scales else None, scales[1] if len(scales) > 1 else None

def run_training(n, x, train_ind, edge_index, density, A, tag, training_cfg, graph_cfg, seed, device="auto", input_features="global", history_path=None, num_layers=3, run_stats=None, scale_extra_layers=True, dropout_p=0.3, dropout_extra_layers=False, architecture="legacy", return_all_scales=False, landmarks=500, pgnn_input="structural"):
    """Run GraphSAGE training and return aligned reconstruction and score."""

    if architecture in ("gat", "gin", "proposed"):
        fields = None
        if architecture != "proposed":
            base = torch.tensor([int(calculate_average_degree(A)), n], dtype=torch.float32).repeat(n, 1)
            fields = torch.cat((base, density.detach().cpu()), dim=1)
        return run_recovery_training(n, x, train_ind, edge_index, A, tag, training_cfg,
                                     seed, resolve_device(device), architecture, landmarks,
                                     history_path, run_stats, return_all_scales, input_fields=fields)
    if architecture in ("position_mlp", "bc_skip", "bc_skip_main", "bc_skip_bypass"):
        return run_position_training(n, x, train_ind, edge_index, tag, training_cfg, seed,
                                     device, landmarks, history_path, run_stats, return_all_scales,
                                     architecture=architecture, density=density, A=A)
    if architecture == "pgnn":
        return run_pgnn_training(n, x, train_ind, edge_index, tag, training_cfg, seed,
                                 device, history_path, run_stats, return_all_scales,
                                 density=density, A=A, pgnn_input=pgnn_input)
    device = resolve_device(device)
    rtlog.logger.info(f"🖥️ Training device: {device}")

    avg_degree = int(calculate_average_degree(A))

    rtlog.logger.info(f"🌟 Avg Degree={avg_degree}")

    X = torch.tensor([[avg_degree, n] for i in range(n)], dtype=torch.float, device=device)
    x_tensor = torch.FloatTensor(x).to(device)
    train_ind = train_ind.to(device)
    density = density.to(device)
    edge_index = edge_index.to(device)

    name = "GraphSAGE_SimpleScale"
    epochs = int(training_cfg.get("epochs", 100))
    lr = float(training_cfg.get("lr", 0.002))
    if epochs < 1:
        raise ValueError("training.epochs must be at least 1")

    seed_everything(seed)
    if architecture == "uniform":
        net = GraphSAGE_UniformScale(input_features, num_layers, dropout_p).to(device)
        scale_extra_layers = dropout_extra_layers = True
    elif architecture == "legacy":
        net = GraphSAGE_SimpleScale(input_features=input_features, num_layers=num_layers,
                                   scale_extra_layers=scale_extra_layers, dropout_p=dropout_p,
                                   dropout_extra_layers=dropout_extra_layers).to(device)
    else:
        raise ValueError(f"Unknown architecture: {architecture!r}")
    name = type(net).__name__
    rtlog.logger.info(f"First-layer input: {input_features} ({GraphSAGE_UniformScale.INPUT_DIMS[input_features]} features); scale branches: 3 structural features")
    num_parameters = sum(parameter.numel() for parameter in net.parameters())
    rtlog.logger.info(f"Architecture: {architecture}; GraphSAGE depth: {num_layers}; trainable parameters: {num_parameters}; "
                f"extra-layer scaling: {scale_extra_layers}; density gates: {net.num_scale_branches}; "
                f"dropout p: {dropout_p}; extra-layer dropout: {dropout_extra_layers}; sites: {net.num_dropout_sites}")
    optimizer = optim.Adam(net.parameters(), lr=lr)
    net.train()

    # Features and graph topology are fixed across epochs: build once outside the loop
    X_with_density = torch.cat([X, density], dim=1)
    data = Data(x=X_with_density, edge_index=edge_index)

    history = []
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    training_start = time.perf_counter()
    for epoch in tqdm.trange(epochs, desc=f"{name}_{tag}_{input_features}_depth{num_layers}"):
        rec = net(data)
        loss = dG(x_tensor[train_ind], rec[train_ind])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if history_path is not None:
            history.append((epoch + 1, float(loss.detach())))

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    if run_stats is not None:
        run_stats.update(num_parameters=num_parameters, train_seconds=time.perf_counter() - training_start,
                         num_scale_branches=net.num_scale_branches, num_dropout_sites=net.num_dropout_sites)

    if history_path is not None:
        with open(history_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["epoch", "train_dG_dropout"])
            writer.writerows(history)

    # Evaluate the final parameters with dropout disabled in every variant.
    net.eval()
    with torch.no_grad():
        if architecture == "uniform":
            final_rec, final_scales = net(data, return_scales=True)
        else:
            final_rec, final_s1, final_s2 = net(data, return_scales=True)
            final_scales = (final_s1, final_s2)

    rec_np = final_rec.detach().cpu().numpy()
    R, _ = orthogonal_procrustes(x, rec_np)
    aligned = rec_np @ R.T

    score = float(dG(torch.FloatTensor(x), torch.FloatTensor(aligned)))

    rtlog.logger.info(f"✅ {name}_{tag}_{input_features} training completed: dG={score:.4f}")
    scales_np = [scale.cpu().numpy() for scale in final_scales]
    if return_all_scales:
        return aligned, score, scales_np
    return aligned, score, scales_np[0], scales_np[1] if len(scales_np) > 1 else None
