import os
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

import torch
import torch.optim as optim
from torch_geometric.data import Data

from utils.model import GraphSAGE_SimpleScale, moon, stationary, dG, seed_everything
from utils.logging import setup_logger, make_run_dir
from utils.datasets import get_dataset_by_name
from utils.visualization import visualize_scale_distribution, spawn_detached_viz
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

def run_training(n, x, train_ind, edge_index, density, A, tag, training_cfg, graph_cfg, seed, device="auto"):
    """Run GraphSAGE training and return aligned reconstruction and score."""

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

    seed_everything(seed)
    net = GraphSAGE_SimpleScale().to(device)
    optimizer = optim.Adam(net.parameters(), lr=lr)
    net.train()
    final_rec = None
    final_s1 = None
    final_s2 = None

    # Features and graph topology are fixed across epochs: build once outside the loop
    X_with_density = torch.cat([X, density], dim=1)
    data = Data(x=X_with_density, edge_index=edge_index)

    for _ in tqdm.trange(epochs, desc=f"{name}_{tag}"):
        rec, s1, s2 = net(data, return_scales=True)
        loss = dG(x_tensor[train_ind], rec[train_ind])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        final_rec = rec
        final_s1 = s1.detach()
        final_s2 = s2.detach()

    rec_np = final_rec.detach().cpu().numpy()
    R, _ = orthogonal_procrustes(x, rec_np)
    aligned = rec_np @ R.T

    score = float(dG(torch.FloatTensor(x), torch.FloatTensor(aligned)))

    logger.info(f"✅ {name}_{tag} training completed: dG={score:.4f}")
    return aligned, score, final_s1.cpu().numpy(), final_s2.cpu().numpy()

def main():
    """Main execution flow."""
    parser = argparse.ArgumentParser(description="Graph Decoding on 2D datasets")
    parser.add_argument("--config", type=str, default="configs/default.yaml", help="Path to YAML config file")
    parser.add_argument("--dataset", type=str, default=None,
                        help="Dataset name: moon, circles, spiral, swissroll2d, scurve2d, clusters, grid, ring, line, wave")
    parser.add_argument("--n", type=int, default=None, help="Number of samples")
    parser.add_argument("--K", type=int, default=None, help="Parameter K for KNN graph")
    parser.add_argument("--seed", type=int, default=None, help="Random seed")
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
    
    # prepare data & construct network
    x, train_ind, D, n = prepare_data(n, dataset_name, train_ratio)
    A_eball, edge_index_eball, density_eball = prepare_eball_features(D, n, graph_cfg)
    A_knn, edge_index_knn, density_knn = prepare_knn_features(D, n, graph_cfg)
    
    viz_results = {}
    
    # run training
    logger.info("🔥 start eball training...")
    aligned_eball, score_eball, s1_eball, s2_eball = run_training(n, x, train_ind, edge_index_eball, density_eball, A_eball, "EBALL", training_cfg, graph_cfg, seed, device)
    viz_results["GraphSAGE_SimpleScale_EBALL"] = (aligned_eball, score_eball)

    scale_output_dir = os.path.join(run_dir, "scale_analysis")
    logger.info(f"📊 Generating scale visualizations...")
    visualize_scale_distribution(s1_eball, s2_eball, scale_output_dir, logger)
    logger.info(f"✅ Scale visualizations saved to: {scale_output_dir}")

    logger.info("🔥 start knn training...")
    aligned_knn, score_knn, s1_knn, s2_knn = run_training(n, x, train_ind, edge_index_knn, density_knn, A_knn, "KNN", training_cfg, graph_cfg, seed, device)
    viz_results["GraphSAGE_SimpleScale_KNN"] = (aligned_knn, score_knn)
    
    # Visualization runs in a detached background process: the main process
    # exits right after training, so the next dataset's training (e.g. the next
    # line of run_knn_eball.sh) starts immediately.
    n_concurrency = int(viz_cfg.get("n_concurrency", 15))
    if args.viz_concurrency is not None:
        n_concurrency = args.viz_concurrency
    log_file = os.path.join(run_dir, f"{dataset_name}.log")
    spawn_detached_viz(log_file, x, A_eball, viz_results, n, dataset_name, viz_cfg, run_dir,
                       n_concurrency=n_concurrency, logger=logger)
    logger.info(f"🎨 visualization started in background, output: {run_dir} (progress: tail -f {log_file})")

if __name__ == "__main__":
    main()
