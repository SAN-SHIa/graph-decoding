import os
import time
import numpy as np
from sklearn.metrics import pairwise_distances
from scipy.sparse import csr_matrix
import networkx as nx
from scipy.linalg import orthogonal_procrustes
import argparse
import yaml
import csv
import logging
import multiprocessing
import json
from pathlib import Path

import torch
import torch.optim as optim
from torch_geometric.data import Data

from geoand.models import GraphSAGE_SimpleScale, GraphSAGE_UniformScale, PositionMLP, BCSkip, moon, stationary, dG, seed_everything
from geoand.position import landmark_features
from geoand.pgnn import anchor_features, PGNNEncoder
from geoand.recovery import run_recovery_training
from geoand.logging import setup_logger, make_run_dir
from geoand.datasets import get_dataset_by_name
from geoand.visualization import visualize_scale_distribution, visualize_uniform_scales, spawn_detached_viz
import tqdm

logger = None

def resolve_device(device_str):
    """Resolve torch device.
    'auto' picks CUDA if available, otherwise CPU.
    (MPS is opt-in only: benchmarked slower than CPU for this small model.)
    """
    if device_str is None or device_str == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")
    return torch.device(device_str)

def load_config(config_path):
    """Load configuration from YAML; missing keys fall back to inline defaults."""
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Config file not found: {config_path}")
    with open(config_path, "r", encoding="utf-8") as f:
        loaded = yaml.safe_load(f) or {}
    if not isinstance(loaded, dict):
        raise ValueError("Config file must be a YAML mapping")
    return loaded

def build_knn_graph(D, K):
    """Construct KNN graph with uniform edge weights of 1/n."""
    n = D.shape[0]
    fr = np.arange(n).repeat(K).reshape(-1)
    to = np.argsort(D, axis=1)[:, 1:K + 1].reshape(-1)
    A = csr_matrix((np.full(n * K, 1.0 / n), (fr, to)), shape=(n, n))
    edge_index = np.vstack([fr, to])
    return A, edge_index

def build_eball_graph(D, epsilon):
    """Construct ε-ball graph with uniform edge weights of 1/n."""
    n = D.shape[0]
    # Create adjacency matrix
    adj = (D < epsilon) & (D > 0)  # Exclude self-connections
    fr, to = np.where(adj)
    
    # Assign the same weight to every existing edge.
    weights = np.full(len(fr), 1.0 / n)
    
    if len(fr) > 0:
        A = csr_matrix((weights, (fr, to)), shape=(n, n))
    else:
        A = csr_matrix((n, n))
    
    edge_index = np.vstack([fr, to]) if len(fr) > 0 else np.empty((2, 0))
    return A, edge_index

def calculate_average_degree(A):
    """Calculate the average degree of each node in the graph"""
    # Use binary connectivity and treat graph as undirected:
    # if i->j or j->i exists, count i-j as one undirected edge.
    A_binary = A.copy()
    A_binary.data[:] = 1
    A_undirected = (A_binary + A_binary.T)
    A_undirected.data[:] = 1

    # Remove self-loops before degree calculation.
    A_undirected.setdiag(0)
    A_undirected.eliminate_zeros()

    # Degree is the number of unique neighbors in the undirected graph.
    degrees = np.array(A_undirected.sum(axis=1)).flatten()

    # Return average degree
    return np.mean(degrees) if len(degrees) > 0 else 0

def compute_symmetric_graph_features(A, n):
    """
    Accelerate computation of symmetric graph features (In-degree, Clustering Coefficient) using matrix operations
    Replaces NetworkX to improve speed on large graphs
    """
    # 1. Compute degree (In-degree = Out-degree for symmetric graphs)
    # A contains weights, but use binary connections for topological feature calculation
    A_bool = (A > 0)
    d = np.array(A_bool.sum(axis=1)).flatten()
    in_deg = d / (np.mean(d) + 1e-9)

    # 2. Compute clustering coefficient
    # For undirected (symmetric) graphs: C_i = (A^3)_ii / (d_i * (d_i - 1))
    # Use dense matrix to compute diagonal of A^3 (N=5000 ~100MB RAM, very fast)
    A_dense = A_bool.astype(np.float32).toarray()
    
    # Compute A^2
    A2 = A_dense @ A_dense
    
    # Compute (A^3)_ii = sum_j (A^2)_ij * A_ji = sum_j (A^2)_ij * A_ij (since symmetric)
    # Efficiently compute diagonal using einsum
    diag_A3 = np.einsum('ij,ij->i', A2, A_dense)
    
    # Compute clustering coefficient
    denom = d * (d - 1)
    clust = np.zeros_like(d, dtype=np.float32)
    mask = denom > 0
    clust[mask] = diag_A3[mask] / denom[mask]
    
    clust = clust / (np.mean(clust) + 1e-9)
    
    return in_deg, clust

def z_score_normalize(arr):
    """Z-score normalization for features to make neural network training stable."""
    return (arr - np.mean(arr)) / (np.std(arr) + 1e-9)

def prepare_data(n, dataset_name="moon", train_ratio=0.7):
    """Prepare dataset and distance matrix."""
    if dataset_name.lower() == "moon":
        x, n = moon(n)
    else:
        x, _ = get_dataset_by_name(dataset_name, n)
        n = len(x)
    
    n_train = int(n * train_ratio)
    train_ind = torch.randperm(n)[:n_train]
    D = pairwise_distances(x)
    return x, train_ind, D, n

def prepare_knn_features(D, n, graph_cfg):
    """Build KNN graph and compute its density features."""
    knn_k_divisor = float(graph_cfg.get("knn_k_divisor", 10.0))
    K = int(np.sqrt(n) * np.log2(n) / knn_k_divisor)
    K = int(graph_cfg.get("K", K))

    K = max(1, K)
    
    A_knn, edge_index_knn = build_knn_graph(D, K)
    edge_index_knn = torch.tensor(edge_index_knn, dtype=torch.long)
    
    avg_degree = calculate_average_degree(A_knn)
    logger.info(f"🌟 KNN Graph: Nodes={n}, Edges={A_knn.nnz}, Avg Degree={avg_degree:.4f}")
    
    pr_knn = stationary(A_knn)
    pr_knn = np.maximum(pr_knn, 1e-9)
    pr_knn = np.clip(pr_knn, a_min=None, a_max=5.0)

    # Symmetrize A_knn to use the fast matrix operation
    A_knn_sym = A_knn + A_knn.T
    in_deg_knn, clust_knn = compute_symmetric_graph_features(A_knn_sym, n)

    # Normalize features
    pr_norm = z_score_normalize(pr_knn)
    in_deg_norm = z_score_normalize(in_deg_knn)
    clust_norm = z_score_normalize(clust_knn)

    density_np_knn = np.vstack([pr_norm, in_deg_norm, clust_norm]).T
    density_knn = torch.FloatTensor(density_np_knn)
    
    return A_knn, edge_index_knn, density_knn

def prepare_eball_features(D, n, graph_cfg):
    """Build E-ball graph and compute its density features."""
    eball_percentile = float(graph_cfg.get("eball_percentile", 5.0))
    scaling_factor = float(graph_cfg.get("eball_scaling_factor", 2.7))
    base_epsilon = np.percentile(D[D > 0], eball_percentile)
    epsilon = base_epsilon * scaling_factor
    logger.info(f"Using scaling factor {scaling_factor}: epsilon={epsilon:.6f}")
    
    A_eball, edge_index_eball = build_eball_graph(D, epsilon)
    edge_index_eball = torch.tensor(edge_index_eball, dtype=torch.long)
    
    avg_degree = calculate_average_degree(A_eball)
    logger.info(f"🌟 E-ball Graph: Nodes={n}, Edges={A_eball.nnz}, Avg Degree={avg_degree:.4f}")
    
    pr_eball = stationary(A_eball)
    pr_eball = np.maximum(pr_eball, 1e-9)
    # Clip extreme values to prevent scaling collapse (cap at 5.0, mean is 1.0)
    pr_eball = np.clip(pr_eball, a_min=None, a_max=5.0)

    in_deg_eball, clust_eball = compute_symmetric_graph_features(A_eball, n)

    # Normalize features to mean 0, std 1 to stabilize NN scale generation
    pr_norm = z_score_normalize(pr_eball)
    in_deg_norm = z_score_normalize(in_deg_eball)
    clust_norm = z_score_normalize(clust_eball)

    density_np_eball = np.vstack([pr_norm, in_deg_norm, clust_norm]).T
    density_eball = torch.FloatTensor(density_np_eball)
    
    return A_eball, edge_index_eball, density_eball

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
    logger.info(f"{name}: landmarks={positions.shape[1]}, output=2, loss=dG, "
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
    logger.info(f"{name}_{tag} completed: dG={score:.6f}")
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
    logger.info(f"{name}: anchor_sets={dists_max.shape[1]}, output=2, loss=dG, dropout=0.5, "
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
    logger.info(f"{name}_{tag} completed: dG={score:.6f}")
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
    logger.info(f"🖥️ Training device: {device}")

    avg_degree = int(calculate_average_degree(A))

    logger.info(f"🌟 Avg Degree={avg_degree}")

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
    logger.info(f"First-layer input: {input_features} ({GraphSAGE_UniformScale.INPUT_DIMS[input_features]} features); scale branches: 3 structural features")
    num_parameters = sum(parameter.numel() for parameter in net.parameters())
    logger.info(f"Architecture: {architecture}; GraphSAGE depth: {num_layers}; trainable parameters: {num_parameters}; "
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

    logger.info(f"✅ {name}_{tag}_{input_features} training completed: dG={score:.4f}")
    scales_np = [scale.cpu().numpy() for scale in final_scales]
    if return_all_scales:
        return aligned, score, scales_np
    return aligned, score, scales_np[0], scales_np[1] if len(scales_np) > 1 else None

def main():
    """Main execution flow."""
    parser = argparse.ArgumentParser(description="Graph Decoding on 2D datasets")
    parser.add_argument("--config", type=str, default="configs/default.yaml", help="Path to YAML config file")
    parser.add_argument("--dataset", type=str, default=None,
                        help="Dataset name: moon, circles, spiral, swissroll2d, scurve2d, clusters, grid, ring, line, wave")
    parser.add_argument("--n", type=int, default=None, help="Number of samples")
    parser.add_argument("--K", type=int, default=None, help="Parameter K for KNN graph")
    parser.add_argument("--seed", type=int, default=None, help="Random seed")
    parser.add_argument("--epochs", type=int, default=None, help="Override training epochs")
    parser.add_argument("--input-features", choices=list(GraphSAGE_SimpleScale.INPUT_DIMS), default=None,
                        help="First-layer input: global (2), local (3), or global_local (5)")
    parser.add_argument("--compare-input-features", action="store_true",
                        help="Train all three input variants on the same graphs and training split")
    parser.add_argument("--landmarks", type=int, default=None, help="Number of graph-hop landmarks for position_mlp/bc_skip (default 500)")
    parser.add_argument("--architecture", choices=["legacy", "uniform", "position_mlp", "bc_skip", "bc_skip_main", "bc_skip_bypass", "pgnn", "gat", "gin", "proposed"], default=None,
                        help="uniform: L complete graph/scale/dropout blocks and a shared MLP head; pgnn: official ICML 2019 P-GNN backbone; "
                             "bc_skip_main/bc_skip_bypass: BCSkip ablations keeping only the GraphSAGE trunk / the position-skip path; legacy: previous architecture")
    parser.add_argument("--pgnn-input", choices=["structural", "ones"], default=None,
                        help="pgnn first-layer input: structural (5 structural fields, like the SAGE baselines) or "
                             "ones (official feature-free treatment: single all-ones column, as in the official "
                             "email dataset / --rm_feature mode)")
    parser.add_argument("--num-layers", type=int, default=None, help="Number of neighbor-aggregating GraphSAGE layers (default: 3)")
    parser.add_argument("--compare-depths", type=int, nargs="+", default=None,
                        help="Compare specified depths on the same graph/split; include 3 as the baseline, e.g. 1 2 3 4 5")
    parser.add_argument("--scale-extra-layers", action=argparse.BooleanOptionalAction, default=None,
                        help="Density-scale each extra 128-channel layer (default: true); --no-scale-extra-layers restores the previous depth experiment")
    parser.add_argument("--dropout-p", type=float, default=None, help="Dropout probability for 128-channel blocks, in [0,1); 0 disables dropout")
    parser.add_argument("--dropout-extra-layers", action=argparse.BooleanOptionalAction, default=None,
                        help="Apply dropout after each extra 128-channel block; placement defaults to the selected config")
    parser.add_argument("--no-viz", action="store_true", help="Skip scale plots and background visualization")
    parser.add_argument("--experiment-dir", type=str, default=None,
                        help="Parent directory shared by dataset runs (default: batch environment or a new tmux-session/time directory)")
    parser.add_argument("--device", type=str, default=None,
                        choices=["auto", "cpu", "cuda", "mps"],
                        help="Device to run training on (default: auto = CUDA > MPS > CPU)")
    parser.add_argument("--viz-concurrency", type=int, default=None,
                        help="Max concurrent background viz workers (flock per GPU; 0 disables the limit)")
    # get config
    args = parser.parse_args()
    config = load_config(args.config)
    task_cfg = config.get("task", {})
    graph_cfg = config.get("graph", {})
    if args.K is not None:
        graph_cfg["K"] = args.K
    training_cfg = config.get("training", {})
    if args.epochs is not None:
        training_cfg["epochs"] = args.epochs
    architecture = args.architecture or config.get("model", {}).get("architecture", "legacy")
    if architecture not in ("legacy", "uniform", "position_mlp", "bc_skip", "bc_skip_main", "bc_skip_bypass", "pgnn", "gat", "gin", "proposed"):
        parser.error(f"Unknown model.architecture: {architecture!r}")
    input_features = args.input_features or config.get("model", {}).get("input_features", "global")
    if input_features not in GraphSAGE_SimpleScale.INPUT_DIMS and not (architecture in ("position_mlp", "bc_skip_bypass") and input_features == "landmark"):
        parser.error(f"Unknown model.input_features: {input_features!r}")
    pgnn_input = args.pgnn_input or config.get("model", {}).get("pgnn_input", "structural")
    if pgnn_input not in ("structural", "ones"):
        parser.error(f"Unknown model.pgnn_input: {pgnn_input!r}")
    if pgnn_input != "structural" and architecture != "pgnn":
        parser.error("--pgnn-input only applies to the pgnn architecture")
    feature_modes = list(GraphSAGE_SimpleScale.INPUT_DIMS) if args.compare_input_features else [input_features]
    num_layers = args.num_layers if args.num_layers is not None else int(config.get("model", {}).get("num_layers", 3))
    scale_extra_layers = (args.scale_extra_layers if args.scale_extra_layers is not None
                          else config.get("model", {}).get("scale_extra_layers", True))
    if not isinstance(scale_extra_layers, bool):
        parser.error("model.scale_extra_layers must be a YAML boolean")
    dropout_p = args.dropout_p if args.dropout_p is not None else config.get("model", {}).get("dropout_p", 0.3)
    dropout_extra_layers = (args.dropout_extra_layers if args.dropout_extra_layers is not None
                            else config.get("model", {}).get("dropout_extra_layers", False))
    if isinstance(dropout_p, bool) or not isinstance(dropout_p, (int, float)) or not 0 <= dropout_p < 1:
        parser.error("model.dropout_p must be a finite number in [0, 1)")
    if not isinstance(dropout_extra_layers, bool):
        parser.error("model.dropout_extra_layers must be a YAML boolean")
    if architecture == "uniform" and (not scale_extra_layers or not dropout_extra_layers):
        parser.error("uniform architecture requires scale_extra_layers=true and dropout_extra_layers=true")
    depths = args.compare_depths if args.compare_depths is not None else [num_layers]
    if architecture != "position_mlp" and (num_layers < 1 or any(depth < 1 for depth in depths) or len(depths) != len(set(depths))):
        parser.error("Depths must be distinct positive integers")
    if args.compare_depths is not None:
        if args.compare_input_features:
            parser.error("Compare depth or input features in a single run, not both")
        if args.num_layers is not None:
            parser.error("Use either --num-layers or --compare-depths")
        if 3 not in depths:
            parser.error("--compare-depths must include depth 3 as the within-architecture baseline")
    landmarks = args.landmarks if args.landmarks is not None else config.get("model", {}).get("landmarks", 500)
    if isinstance(landmarks, bool) or not isinstance(landmarks, int) or landmarks < 1:
        parser.error("model.landmarks must be a positive integer")
    if architecture in ("position_mlp", "bc_skip", "bc_skip_main", "bc_skip_bypass", "pgnn", "gat", "gin", "proposed"):
        overrides_used = (args.compare_depths is not None or args.compare_input_features or args.num_layers is not None
                          or args.input_features is not None or args.dropout_p is not None
                          or args.scale_extra_layers is not None or args.dropout_extra_layers is not None
                          or (args.landmarks is not None and architecture == "pgnn"))
        if overrides_used:
            parser.error(f"{architecture} has a fixed architecture; depth/input/gate/dropout"
                         + ("/landmark" if architecture == "pgnn" else "") + " overrides are unsupported")
        input_features = ("landmark" if architecture in ("position_mlp", "bc_skip_bypass")
                          else ("ones" if pgnn_input == "ones" else "global_local"))
        if architecture in ("gat", "gin", "proposed"):
            input_features = "scalar_n" if architecture == "proposed" else "global_local"
        feature_modes = [input_features]
        num_layers = {"position_mlp": 0, "bc_skip": 3, "bc_skip_main": 3, "bc_skip_bypass": 0, "pgnn": 2, "gat": 3, "gin": 3, "proposed": 0}[architecture]
        depths = [num_layers]
        scale_extra_layers = dropout_extra_layers = False
        dropout_p = {"position_mlp": 0.0, "bc_skip": .3, "bc_skip_main": .3, "bc_skip_bypass": 0.0, "pgnn": .5, "gat": .5, "gin": .5, "proposed": 0.0}[architecture]
    runtime_cfg = config.get("runtime", {})
    viz_cfg = config.get("visualization", {})
    n = args.n if args.n is not None else int(task_cfg.get("n", 5000))
    dataset_name = args.dataset if args.dataset is not None else task_cfg.get("dataset", "moon")
    train_ratio = float(task_cfg.get("train_ratio", 0.7))
    # log & seed & device
    global logger
    seed = args.seed if args.seed is not None else int(runtime_cfg.get("seed", 0))
    run_dir = make_run_dir(dataset_name=dataset_name, experiment_dir=args.experiment_dir, seed=seed)
    logger = setup_logger("semi_moon", dataset_name=dataset_name, log_dir=run_dir)
    logger.info(f"📂 Output directory: {run_dir}")

    seed_everything(seed)

    device_str = args.device if args.device is not None else runtime_cfg.get("device", "auto")
    device = resolve_device(device_str)

    logger.info(f"🚀 Running on dataset: {dataset_name}")
    logger.info(f"📌 Config: n={n}, train_ratio={train_ratio}, seed={seed}")
    logger.info(f"🖥️ Device: {device}")
    if architecture in ("position_mlp", "bc_skip", "bc_skip_main", "bc_skip_bypass", "pgnn", "gat", "gin", "proposed") and not args.no_viz:
        logger.info("This architecture skips legacy GraphSAGE-labelled plots. "
                    "Reconstructions and weights will be saved beside each training CSV.")
    
    # prepare data & construct network
    x, train_ind, D, n = prepare_data(n, dataset_name, train_ratio)
    A_eball, edge_index_eball, density_eball = prepare_eball_features(D, n, graph_cfg)
    A_knn, edge_index_knn, density_knn = prepare_knn_features(D, n, graph_cfg)
    
    n_concurrency = int(viz_cfg.get("n_concurrency", 15))
    if args.viz_concurrency is not None:
        n_concurrency = args.viz_concurrency
    log_file = os.path.join(run_dir, f"{dataset_name}.log")

    # Record the effective CLI/config choices alongside the comparison metrics.
    effective_config = {
        "task": {**task_cfg, "dataset": dataset_name, "n": n, "train_ratio": train_ratio},
        "graph": graph_cfg,
        "training": {"epochs": 100, "lr": 0.002, **training_cfg},
        "model": {"architecture": architecture, "input_features": input_features, "compared_input_features": feature_modes,
                  "num_layers": num_layers, "compared_depths": depths, "scale_extra_layers": scale_extra_layers,
                  "dropout_p": dropout_p, "dropout_extra_layers": dropout_extra_layers,
                  **({"landmarks": landmarks, "loss": "dG", "output_dim": 2,
                      "disconnected_policy": "error"} if architecture in ("position_mlp", "bc_skip", "bc_skip_main", "bc_skip_bypass") else
                     {"anchor_sampling": "official get_random_anchorset(c=1), once per graph and seed",
                      "anchor_distance": "unweighted undirected shortest paths, weight 1/(1+hops)",
                      "official_pgnn_commit": "74a7d3ed4af435d74dccc7bb8751d3f1789c5bce",
                      "pgnn_input": pgnn_input,
                      "loss": "dG", "output_dim": 2, "disconnected_policy": "error"} if architecture == "pgnn" else
                     {"landmarks": landmarks, "loss": "dG", "output_dim": 2,
                      "evaluation": "final updated weights, dropout disabled, last sampled input"}
                     if architecture in ("gat", "gin", "proposed") else {})},
        "runtime": {**runtime_cfg, "seed": seed, "device": str(device)},
        "visualization": {**viz_cfg, "n_concurrency": n_concurrency, "enabled": not args.no_viz},
    }
    with open(os.path.join(run_dir, "run_config.yaml"), "w", encoding="utf-8") as f:
        yaml.safe_dump(effective_config, f, sort_keys=False)

    test_mask = torch.ones(n, dtype=torch.bool)
    test_mask[train_ind] = False
    x_cpu = torch.as_tensor(x, dtype=torch.float32)
    metrics_path = os.path.join(run_dir, "metrics.csv")
    fields = ["dataset", "seed", "n", "graph", "architecture", "input_features", "in_channels", "num_layers", "scale_extra_layers", "num_scale_branches", "dropout_p", "dropout_extra_layers", "num_dropout_sites", "num_parameters", "train_seconds",
              "epochs", "lr", "train_nodes", "test_nodes", "dG_all", "dG_train", "dG_test",
              "landmarks", "position_preprocessing_seconds", "anchor_sets", "anchor_preprocessing_seconds", "recovery_preprocessing_seconds"]
    with open(metrics_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for mode, depth in [(mode, depth) for mode in feature_modes for depth in depths]:
            # All variants reuse these exact graph tensors, densities and indices.
            if args.compare_depths is not None:
                mode_dir = os.path.join(run_dir, f"depth_{depth}")
            else:
                mode_dir = os.path.join(run_dir, mode) if args.compare_input_features else run_dir
            os.makedirs(mode_dir, exist_ok=True)
            viz_results = {}
            for tag, A, edge_index, density in [
                ("EBALL", A_eball, edge_index_eball, density_eball),
                ("KNN", A_knn, edge_index_knn, density_knn),
            ]:
                run_stats = {}
                aligned, score, scales = run_training(
                    n, x, train_ind, edge_index, density, A, tag,
                    training_cfg, graph_cfg, seed, device, input_features=mode,
                    history_path=os.path.join(mode_dir, f"training_{tag.lower()}.csv"),
                    num_layers=depth, run_stats=run_stats, scale_extra_layers=scale_extra_layers,
                    dropout_p=dropout_p, dropout_extra_layers=dropout_extra_layers,
                    architecture=architecture, return_all_scales=True, landmarks=landmarks,
                    pgnn_input=pgnn_input)
                rec_cpu = torch.as_tensor(aligned, dtype=torch.float32)
                train_score = float(dG(x_cpu[train_ind], rec_cpu[train_ind])) if len(train_ind) else float("nan")
                test_score = float(dG(x_cpu[test_mask], rec_cpu[test_mask])) if test_mask.any() else float("nan")
                writer.writerow({
                    "dataset": dataset_name, "seed": seed, "n": n, "graph": tag,
                    "architecture": architecture, "input_features": mode,
                    "in_channels": (1 if architecture == "proposed" else
                                    5 if architecture in ("gat", "gin") else
                                    min(n, landmarks) if architecture in ("position_mlp", "bc_skip_bypass") else
                                    37 if architecture in ("bc_skip", "bc_skip_main") else
                                    1 if architecture == "pgnn" and pgnn_input == "ones" else
                                    5 if architecture == "pgnn" else GraphSAGE_SimpleScale.INPUT_DIMS[mode]),
                    "num_layers": depth, "scale_extra_layers": scale_extra_layers,
                    "dropout_p": dropout_p, "dropout_extra_layers": dropout_extra_layers, **run_stats,
                    "epochs": int(training_cfg.get("epochs", 100)), "lr": float(training_cfg.get("lr", 0.002)),
                    "train_nodes": len(train_ind), "test_nodes": int(test_mask.sum()),
                    "dG_all": score, "dG_train": train_score, "dG_test": test_score,
                })
                f.flush()
                logger.info(f"{tag}/{mode}/depth{depth}: dG_all={score:.6f}, dG_train={train_score:.6f}, dG_test={test_score:.6f}")
                viz_results[f"GraphSAGE_SimpleScale_{tag}"] = (aligned, score)
                if not args.no_viz and architecture not in ("position_mlp", "bc_skip", "bc_skip_main", "bc_skip_bypass", "pgnn", "gat", "gin", "proposed"):
                    scale_dir = os.path.join(mode_dir, "scale_analysis", tag.lower())
                    if architecture == "uniform":
                        visualize_uniform_scales(scales, scale_dir, logger)
                    else:
                        visualize_scale_distribution(scales[0], scales[1], scale_dir, logger)

            if not args.no_viz and architecture not in ("position_mlp", "bc_skip", "bc_skip_main", "bc_skip_bypass", "pgnn", "gat", "gin", "proposed"):
                # Comparison workers get separate logs while training continues.
                viz_log_file = os.path.join(mode_dir, "visualization.log") if args.compare_input_features or args.compare_depths is not None else log_file
                spawn_detached_viz(viz_log_file, x, A_eball, viz_results, n, dataset_name, viz_cfg, mode_dir,
                                   n_concurrency=n_concurrency, logger=logger)
                logger.info(f"🎨 visualization started in background, output: {mode_dir} (progress: tail -f {viz_log_file})")
    logger.info(f"Comparison metrics saved to: {metrics_path}")

if __name__ == "__main__":
    main()
