"""Data and graph-only inputs. Labels never enter GraphInputs or an encoder."""
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import networkx as nx
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import eigsh
from sklearn.model_selection import train_test_split
import torch
from torch_geometric.datasets import Amazon, Coauthor, Planetoid
from torch_geometric.transforms import LargestConnectedComponents
from torch_geometric.utils import remove_self_loops, to_undirected

ROOT = Path(__file__).resolve().parents[1]
DATASETS = ("Cora", "CiteSeer", "PubMed", "CS", "Physics", "Computers", "Photo")


@dataclass
class GraphInputs:
    base: torch.Tensor
    structural: torch.Tensor
    edge_index: torch.Tensor
    degree: torch.Tensor

    @property
    def num_nodes(self):
        return self.base.shape[0]

    def to(self, device):
        return GraphInputs(*(t.to(device) for t in
                             (self.base, self.structural, self.edge_index, self.degree)))


def graph_hash(edge_index, num_nodes):
    h = hashlib.sha256(str(num_nodes).encode())
    h.update(edge_index.cpu().numpy().astype("<i8").tobytes())
    return h.hexdigest()


def zscore(values):
    values = np.asarray(values, dtype=np.float64)
    return ((values - values.mean()) / (values.std() + 1e-9)).astype(np.float32)


def make_inputs(edge_index, num_nodes):
    """Match ours: [integer mean degree, n], plus z-scored centrality/degree/clustering.

    Its original stationary(A) applied to non-row-normalized adjacency is an
    eigenvector centrality. We preserve that descriptor, name it accurately,
    and compute it deterministically on the undirected largest component.
    """
    edge_index, _ = remove_self_loops(edge_index.cpu())
    edge_index = to_undirected(edge_index, num_nodes=num_nodes)
    src, dst = edge_index.numpy()
    adjacency = sp.csr_matrix((np.ones(len(src)), (src, dst)), shape=(num_nodes, num_nodes))
    degree = np.asarray(adjacency.sum(axis=1)).ravel()
    if num_nodes <= 2:
        _, vecs = np.linalg.eigh(adjacency.toarray())
        centrality = np.abs(vecs[:, -1])
    else:
        _, vecs = eigsh(adjacency, k=1, which="LA", v0=np.ones(num_nodes), tol=1e-8)
        centrality = np.abs(vecs[:, 0])
    centrality = centrality / centrality.sum() * num_nodes
    centrality = np.clip(centrality, 1e-9, 5.0)
    graph = nx.from_scipy_sparse_array(adjacency)
    clustering = np.fromiter(nx.clustering(graph).values(), dtype=np.float64, count=num_nodes)
    # Keep the normalization order of src/main.py for numerical compatibility.
    degree_relative = degree / (degree.mean() + 1e-9)
    clustering_relative = clustering / (clustering.mean() + 1e-9)
    structural = np.column_stack((zscore(centrality), zscore(degree_relative),
                                  zscore(clustering_relative)))
    base = torch.tensor([int(degree.mean()), num_nodes], dtype=torch.float32).repeat(num_nodes, 1)
    return GraphInputs(base, torch.from_numpy(structural), edge_index,
                       torch.from_numpy(degree.astype(np.int64)))


def class_splits(y, seed=0):
    """Author protocol for Coauthor/Amazon: 20 train + 30 validation per class."""
    masks = {name: torch.zeros(len(y), dtype=torch.bool) for name in ("train", "val", "test")}
    for label in torch.unique(y).tolist():
        indices = np.flatnonzero(y.numpy() == label)
        if len(indices) <= 50:
            raise ValueError(f"Class {label} has only {len(indices)} nodes; cannot use author split")
        train, rest = train_test_split(indices, train_size=20, random_state=seed)
        val, test = train_test_split(rest, train_size=30, random_state=seed)
        for name, idx in zip(masks, (train, val, test)):
            masks[name][torch.from_numpy(idx)] = True
    return masks


def validate_splits(y, masks):
    occupied = torch.zeros(len(y), dtype=torch.int64)
    for name, mask in masks.items():
        if mask.dtype != torch.bool or mask.shape != y.shape or not mask.any():
            raise ValueError(f"Invalid {name} mask")
        occupied += mask.long()
    if occupied.max() > 1:
        raise ValueError("Train/validation/test masks overlap")
    if set(y[masks["train"]].tolist()) != set(y.tolist()):
        raise ValueError("A class has no training nodes after largest-component filtering")


def load_graph(name, split_seed=0):
    if name not in DATASETS:
        raise ValueError(f"Unknown dataset {name}; choose from {DATASETS}")
    cache_dir = ROOT / "data" / "prepared"
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache = cache_dir / f"{name}_split{split_seed}_v1.pt"
    if cache.exists():
        saved = torch.load(cache, map_location="cpu", weights_only=True)
    else:
        root = str(ROOT / "data" / "raw_datasets")
        if name in ("Cora", "CiteSeer", "PubMed"):
            dataset = Planetoid(root=root, name=name)
        elif name in ("CS", "Physics"):
            dataset = Coauthor(root=root, name=name)
        else:
            dataset = Amazon(root=root, name=name)
        raw = dataset[0]
        original_n = raw.num_nodes
        original_feature_dim = raw.x.shape[1]
        raw.original_id = torch.arange(original_n)
        raw = LargestConnectedComponents()(raw)
        # Original attributes are discarded here and absent from the prepared cache.
        raw.num_nodes = raw.x.shape[0]
        raw.x = None
        inputs = make_inputs(raw.edge_index, raw.num_nodes)
        masks = ({key: raw[f"{key}_mask"].clone() for key in ("train", "val", "test")}
                 if "train_mask" in raw else class_splits(raw.y, split_seed))
        validate_splits(raw.y, masks)
        digest = graph_hash(inputs.edge_index, inputs.num_nodes)
        metadata = {
            "dataset": name, "original_nodes": original_n,
            "nodes": inputs.num_nodes, "undirected_edges": inputs.edge_index.shape[1] // 2,
            "discarded_attribute_dimension": original_feature_dim,
            "original_attributes_used": False, "largest_connected_component": True,
            "classes": int(raw.y.max()) + 1, "split_seed": split_seed,
            "split": "public_filtered_to_lcc" if "train_mask" in raw else "20_train_30_val_per_class",
            "split_sizes": {key: int(mask.sum()) for key, mask in masks.items()},
            "graph_sha256": digest,
            "structural_features": ["adjacency_eigenvector_centrality", "degree", "clustering"],
        }
        saved = dict(base=inputs.base, structural=inputs.structural, edge_index=inputs.edge_index,
                     degree=inputs.degree, y=raw.y, masks=masks,
                     original_id=raw.original_id, metadata=metadata)
        torch.save(saved, cache)
        cache.with_suffix(".json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    validate_splits(saved["y"], saved["masks"])
    inputs = GraphInputs(*(saved[key] for key in ("base", "structural", "edge_index", "degree")))
    return inputs, saved["y"], saved["masks"], saved["metadata"]


def paper_inputs(inputs, seed, landmarks=500):
    """Author's synthetic inputs [in+out degree, n, m landmark indicators]."""
    n = inputs.num_nodes
    generator = torch.Generator().manual_seed(seed)
    selected = torch.randperm(n, generator=generator)[:min(landmarks, n)]
    indicators = torch.zeros(n, len(selected))
    indicators[selected, torch.arange(len(selected))] = 1
    return torch.cat((torch.stack((2 * inputs.degree.float(), torch.full((n,), float(n))), 1),
                      indicators), dim=1)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=list(DATASETS))
    args = parser.parse_args()
    for name in args.datasets:
        *_, metadata = load_graph(name)
        print(json.dumps(metadata), flush=True)
