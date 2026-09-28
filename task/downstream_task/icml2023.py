"""Faithful numerical port of joisino/gnnrecover's downstream reconstruction.

Preserves H = I - 11^T/n, eigenvalues rather than their square roots, duplicated
edges, exponent 1/4, and nearest-landmark extension. These are author-code
choices, not silently replaced with conventional MDS. No trainable parameters.
"""
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import shortest_path


def reconstruct(inputs, seed=0, dim=8, landmarks=500):
    n = inputs.num_nodes
    m = min(landmarks, n)
    if not 1 <= dim <= m:
        raise ValueError("Embedding dimension must be between 1 and the number of landmarks")
    edge_index = inputs.edge_index.cpu().numpy()
    degree = 2 * inputs.degree.cpu().numpy().astype(np.float64)
    fr = np.concatenate((edge_index[0], edge_index[1]))
    to = np.concatenate((edge_index[1], edge_index[0]))
    # The author normalizes rows before stationary(A). On this connected
    # undirected graph the same normalized stationary vector is exactly n*d/sum(d).
    pr = np.maximum(n * degree / degree.sum(), 1e-9)
    rng = np.random.RandomState(seed)
    selected = rng.choice(np.arange(n), m, replace=False)
    unselected = np.setdiff1d(np.arange(n), selected)
    scale = (degree / (pr * n * n)) ** 0.25
    weights = csr_matrix((scale[fr], (fr, to)), shape=(n, n))
    distances = shortest_path(weights, directed=True, indices=selected)
    if not np.isfinite(distances).all():
        raise ValueError("ICML recovery requires the largest connected component")
    landmark_distances = distances[:, selected]
    squared = ((landmark_distances + landmark_distances.T) / 2) ** 2
    center = np.eye(m) - np.ones(m) / n
    kernel = -center @ squared @ center / 2
    eigenvalues, eigenvectors = np.linalg.eigh(kernel)
    landmark_embedding = eigenvectors[:, -dim:] @ np.diag(eigenvalues[-dim:])
    embedding = np.zeros((n, dim))
    embedding[selected] = landmark_embedding
    embedding[unselected] = landmark_embedding[distances[:, unselected].argmin(axis=0)]
    return embedding.astype(np.float32), {
        "method": "icml2023", "landmarks": m, "dimension": dim,
        "trainable_parameters": 0, "encoder_uses_class_labels": False,
        "stationary_solver": "exact_undirected_degree_formula",
        "source": "https://github.com/joisino/gnnrecover/blob/main/accuracy_of_recovered_features.py",
    }

