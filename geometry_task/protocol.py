"""Graph preparation, paired training, and train-calibrated geometry evaluation."""
from dataclasses import dataclass
import hashlib
import importlib.util
from pathlib import Path
import time

import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import eigsh
from sklearn.metrics import pairwise_distances
import torch
import torch.nn.functional as F

from downstream_task.models import make_model

PROJECT = Path(__file__).resolve().parents[1]


@dataclass
class GraphInputs:
    base: torch.Tensor
    structural: torch.Tensor
    edge_index: torch.Tensor
    degree: torch.Tensor

    @property
    def num_nodes(self):
        return len(self.base)

    def to(self, device):
        return GraphInputs(*(getattr(self, key).to(device) for key in
                             ('base', 'structural', 'edge_index', 'degree')))


def array_hash(*arrays):
    h = hashlib.sha256()
    for value in arrays:
        a = np.ascontiguousarray(value)
        h.update(str(a.dtype).encode())
        h.update(str(a.shape).encode())
        h.update(a.tobytes())
    return h.hexdigest()


def state_hash(state):
    h = hashlib.sha256()
    for name, tensor in sorted(state.items()):
        h.update(name.encode())
        h.update(array_hash(tensor.detach().cpu().numpy()).encode())
    return h.hexdigest()


def coordinates(dataset, n, seed):
    # Use the existing generators without changing their fixed-seed conventions.
    spec = importlib.util.spec_from_file_location('geometry_source_datasets',
                                                 PROJECT / 'src/utils/datasets.py')
    source = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(source)
    np.random.seed(seed)
    x, _ = source.get_dataset_by_name(dataset, n)
    return np.asarray(x, dtype=np.float32)


def prepare_graph(x, kind, k, percentile, factor, split_seed, train_ratio, device):
    n = len(x)
    distance = pairwise_distances(x.astype(np.float64))
    if kind == 'knn':
        np.fill_diagonal(distance, np.inf)
        neighbors = np.argsort(distance, axis=1, kind='stable')[:, :k]
        adjacency = np.zeros((n, n), dtype=bool)
        adjacency[np.arange(n)[:, None], neighbors] = True
        adjacency |= adjacency.T.copy()
        epsilon = None
    else:
        epsilon = float(np.percentile(distance[distance > 0], percentile) * factor)
        adjacency = (distance > 0) & (distance < epsilon)
    del distance
    np.fill_diagonal(adjacency, False)
    row, col = np.nonzero(adjacency)
    degree = adjacency.sum(1)
    if not len(row) or len(row) == n * (n - 1):
        raise ValueError('Graph must contain edges and nonedges')
    a = sparse.csr_matrix(adjacency, dtype=np.float64)
    _, vectors = eigsh(a, k=1, which='LA', v0=np.ones(n), tol=1e-8)
    centrality = np.abs(vectors[:, 0])
    centrality = np.clip(centrality / centrality.sum() * n, 1e-9, 5.0)
    # Dense BLAS is efficient for the original dense synthetic graphs; N=5000
    # needs ~300 MB here, instead of Python triangle enumeration.
    dense = torch.tensor(adjacency, dtype=torch.float32, device=device)
    triangles = ((dense @ dense) * dense).sum(1).cpu().numpy()
    del dense
    clustering = triangles / np.maximum(degree * (degree - 1), 1)
    def zscore(v):
        return ((v - v.mean()) / (v.std() + 1e-9)).astype(np.float32)
    structural = np.column_stack((zscore(centrality),
                                  zscore(degree / (degree.mean() + 1e-9)),
                                  zscore(clustering / (clustering.mean() + 1e-9))))
    base = np.tile(np.array([int(degree.mean()), n], dtype=np.float32), (n, 1))
    edge_index = np.stack((row, col)).astype(np.int64)
    permutation = np.random.RandomState(split_seed).permutation(n)
    train = np.zeros(n, dtype=bool)
    train[permutation[:int(n * train_ratio)]] = True
    meta = dict(nodes=n, undirected_edges=len(row)//2, average_degree=float(degree.mean()),
                components=int(connected_components(a, directed=False)[0]), epsilon=epsilon,
                train_nodes=int(train.sum()), test_nodes=int((~train).sum()),
                coordinate_sha256=array_hash(x), graph_sha256=array_hash(edge_index),
                inputs_sha256=array_hash(base, structural), split_sha256=array_hash(train))
    graph = GraphInputs(torch.from_numpy(base), torch.from_numpy(structural),
                        torch.from_numpy(edge_index), torch.from_numpy(degree.astype(np.int64)))
    return graph, train, meta


class EdgeSampler:
    """Independent NumPy RNG: sampling does not change model/dropout randomness."""
    def __init__(self, graph, seed):
        edges = graph.edge_index.cpu().numpy()
        self.positive = edges[:, edges[0] < edges[1]]
        self.n = graph.num_nodes
        self.adjacency = np.zeros((self.n, self.n), dtype=bool)
        self.adjacency[edges[0], edges[1]] = True
        self.rng = np.random.RandomState(seed)

    def sample(self, max_edges):
        count = min(max_edges, self.positive.shape[1])
        pos = self.positive[:, self.rng.choice(self.positive.shape[1], count, replace=False)]
        chunks, remaining = [], count
        for _ in range(1000):
            ends = self.rng.randint(self.n, size=(2, max(remaining * 3, 32)))
            good = (ends[0] != ends[1]) & ~self.adjacency[ends[0], ends[1]]
            accepted = np.sort(ends[:, good], axis=0)[:, :remaining]
            chunks.append(accepted)
            remaining -= accepted.shape[1]
            if remaining == 0:
                return torch.from_numpy(pos), torch.from_numpy(np.concatenate(chunks, axis=1))
        raise RuntimeError('Negative sampling failed; graph may be nearly complete')


def dg_loss(prediction, target):
    # Same orthogonal minimum as src/utils/model.py:dG. The optimal alignment
    # is held fixed in backward; this avoids singular-vector derivatives at
    # repeated singular values while differentiating the minimized squared loss.
    with torch.no_grad():
        u, _, vh = torch.linalg.svd(target.T @ prediction, full_matrices=False)
        rotation = u @ vh
    return ((target @ rotation - prediction).square().sum(1)).mean()


def fit_encoder(graph, method, objective, seed, epochs, lr, max_edges, device,
                coordinate_supervision=None, log_every=25):
    """Edge branch receives no coordinates or split; dg receives train rows only."""
    if objective == 'edge' and coordinate_supervision is not None:
        raise ValueError('Edge training must not receive coordinate supervision')
    if objective == 'dg' and coordinate_supervision is None:
        raise ValueError('dg requires training coordinates')
    torch.manual_seed(seed)
    if device == 'cuda':
        torch.cuda.manual_seed_all(seed)
    model = make_model(method, graph, dim=2).to(device)
    initial_hash = state_hash(model.state_dict())
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=0)
    inputs = graph.to(device)
    sampler = EdgeSampler(graph, seed + 7103) if objective == 'edge' else None
    if objective == 'dg':
        ids, target = (v.to(device) for v in coordinate_supervision)
    history = []
    start = time.perf_counter()
    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        z = model(inputs)
        if objective == 'dg':
            loss = dg_loss(z[ids], target)
        else:
            pos, neg = (v.to(device) for v in sampler.sample(max_edges))
            pos_logits = (z[pos[0]] * z[pos[1]]).sum(-1)
            neg_logits = (z[neg[0]] * z[neg[1]]).sum(-1)
            loss = (F.binary_cross_entropy_with_logits(pos_logits, torch.ones_like(pos_logits))
                    + F.binary_cross_entropy_with_logits(neg_logits, torch.zeros_like(neg_logits))) / 2
        if not torch.isfinite(loss):
            raise FloatingPointError(f'{method}/{objective}: nonfinite loss')
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        history.append(dict(epoch=epoch, loss=float(loss.detach()), gradient_norm=float(norm)))
        if epoch == 1 or epoch % log_every == 0 or epoch == epochs:
            print(f'  {method}/{objective} epoch={epoch}/{epochs} loss={history[-1]["loss"]:.6g}', flush=True)
    model.eval()
    with torch.no_grad():
        z = model(inputs).cpu().numpy()
    if not np.isfinite(z).all():
        raise FloatingPointError('Nonfinite output')
    state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    details = dict(initial_state_sha256=initial_hash, epochs=epochs,
                   parameters=sum(p.numel() for p in model.parameters()),
                   training_seconds=time.perf_counter()-start,
                   coordinate_supervision=objective == 'dg', checkpoint_selection='final_epoch_eval_mode',
                   embedding_mean_std=float(z.std(0).mean()), history=history)
    return z, state, details


def fit_alignment(z, x, similarity=False):
    z, x = z.astype(np.float64), x.astype(np.float64)
    zmean = z.mean(0) if similarity else np.zeros(2)
    xmean = x.mean(0) if similarity else np.zeros(2)
    zz, xx = z-zmean, x-xmean
    u, singular, vh = np.linalg.svd(zz.T @ xx, full_matrices=False)
    rotation = u @ vh
    energy = float(np.square(zz).sum())
    scale = float(singular.sum()/energy) if similarity and energy > 1e-20 else (0.0 if similarity else 1.0)
    return dict(rotation=rotation.tolist(), scale=scale, source_mean=zmean.tolist(),
                target_mean=xmean.tolist(), source_energy=energy)


def apply_alignment(z, alignment):
    return ((z-np.array(alignment['source_mean'])) @ np.array(alignment['rotation'])
            * alignment['scale'] + np.array(alignment['target_mean']))


def evaluate(z, x, train):
    z, x = z.astype(np.float64), x.astype(np.float64)
    test = ~train
    rigid = fit_alignment(z[train], x[train])
    similarity = fit_alignment(z[train], x[train], similarity=True)
    rigid_z, similarity_z = apply_alignment(z, rigid), apply_alignment(z, similarity)
    mse = lambda a, b: float(np.square(a-b).sum(1).mean())
    metrics = dict(test_rigid_mse=mse(rigid_z[test], x[test]),
                   train_rigid_mse=mse(rigid_z[train], x[train]),
                   test_similarity_mse=mse(similarity_z[test], x[test]),
                   train_similarity_mse=mse(similarity_z[train], x[train]))
    variance = float(np.square(x[test]-x[test].mean(0)).sum(1).mean())
    metrics['test_similarity_nmse'] = metrics['test_similarity_mse']/max(variance, 1e-20)
    for name, mask in [('test', test), ('all', np.ones(len(x), dtype=bool))]:
        aligned = apply_alignment(z[mask], fit_alignment(z[mask], x[mask]))
        metrics[f'{name}_dg'] = mse(aligned, x[mask])
    # Target-free constant predictor, calibrated only with training coordinates.
    metrics['test_train_mean_mse'] = mse(np.tile(x[train].mean(0), (test.sum(), 1)), x[test])
    return metrics, dict(rigid=rigid, similarity=similarity), rigid_z, similarity_z
