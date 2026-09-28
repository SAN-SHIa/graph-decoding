import numpy as np
from scipy.sparse import csr_matrix
from sklearn.metrics import pairwise_distances
import torch
from geoand.data.datasets import moon, get_dataset_by_name
from geoand.training.features import stationary
from geoand.runtime import logging as rtlog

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
    rtlog.logger.info(f"🌟 KNN Graph: Nodes={n}, Edges={A_knn.nnz}, Avg Degree={avg_degree:.4f}")
    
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
    rtlog.logger.info(f"Using scaling factor {scaling_factor}: epsilon={epsilon:.6f}")
    
    A_eball, edge_index_eball = build_eball_graph(D, epsilon)
    edge_index_eball = torch.tensor(edge_index_eball, dtype=torch.long)
    
    avg_degree = calculate_average_degree(A_eball)
    rtlog.logger.info(f"🌟 E-ball Graph: Nodes={n}, Edges={A_eball.nnz}, Avg Degree={avg_degree:.4f}")
    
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
