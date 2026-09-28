from scipy.sparse.linalg import eigs

"""Graph-only landmark preprocessing. Coordinates/Euclidean distances are not accepted."""
import time
import hashlib
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import shortest_path, connected_components
import torch

def landmark_features(edge_index, num_nodes, landmarks=500, seed=0):
    if isinstance(landmarks, bool) or not isinstance(landmarks, int) or landmarks < 1:
        raise ValueError("landmarks must be a positive integer")
    if num_nodes < 2:
        raise ValueError("PositionMLP requires at least two nodes")
    start = time.perf_counter()
    edges = edge_index.detach().cpu().numpy()
    if edges.ndim != 2 or edges.shape[0] != 2 or not np.issubdtype(edges.dtype, np.integer):
        raise ValueError("edge_index must have integer shape (2, E)")
    if edges.size and (edges.min() < 0 or edges.max() >= num_nodes):
        raise ValueError("Invalid node index")
    adjacency = csr_matrix((np.ones(edges.shape[1]), edges), shape=(num_nodes, num_nodes))
    components = connected_components(adjacency, directed=False, return_labels=False)
    if components != 1:
        raise ValueError(f"PositionMLP needs a connected undirected graph; found {components} components. "
                         "No silent node removal, Euclidean-distance filling or graph rewiring is performed.")
    selected = np.random.RandomState(seed).choice(num_nodes, min(num_nodes, landmarks), replace=False)
    distances = shortest_path(adjacency, directed=False, unweighted=True, indices=selected).T
    transformed = np.log1p(distances)
    mean, std = transformed.mean(0), transformed.std(0)
    positions = np.ascontiguousarray((transformed - mean) / (std + 1e-9), dtype=np.float32)
    if not np.isfinite(positions).all():
        raise ValueError("Nonfinite landmark features")
    return torch.from_numpy(positions), {
        "landmark_nodes": selected.tolist(), "landmarks_requested": landmarks,
        "landmarks": len(selected), "distance": "unweighted_undirected_graph_shortest_path",
        "normalization": "log1p_then_graph_column_zscore", "column_mean": mean.tolist(),
        "column_std": std.tolist(), "position_sha256": hashlib.sha256(positions.tobytes()).hexdigest(),
        "preprocessing_seconds": time.perf_counter() - start,
        "disconnected_policy": "error", "original_coordinates_used_for_features": False,
    }

def stationary(A):
    eig = eigs(A.T)
    ind = eig[0].real.argsort()[-1]
    est = eig[1][:, ind].real
    pr = est / est.sum() * A.shape[0]
    return pr
