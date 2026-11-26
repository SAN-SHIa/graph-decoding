"""Exact graph-only FPS with midpoint backtracking; no target inputs."""
import hashlib
from pathlib import Path
import subprocess
import tempfile

import numpy as np
from scipy.sparse.csgraph import connected_components

HERE = Path(__file__).resolve().parent
POLICIES = ('random', 'fps', 'midpoint')


def binary():
    source = HERE / 'exact_bfs.cpp'
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    target = Path(tempfile.gettempdir()) / ('geoand_midpoint_' + digest[:20])
    if not target.exists():
        with tempfile.TemporaryDirectory(prefix='midpoint_build_') as tmp:
            staged = Path(tmp) / 'bfs'
            subprocess.run(['g++', '-O3', '-std=c++17', str(source), '-o', str(staged)],
                           check=True, capture_output=True)
            staged.replace(target)
    return target


def priority_for(n, seed):
    return np.random.RandomState(seed).choice(n, n, replace=False)


def select(a, count, seed, policy):
    if policy not in POLICIES or a.shape[0] != a.shape[1] or not 1 <= count <= a.shape[0]:
        raise ValueError('Invalid policy, adjacency or budget')
    # Topology only; zero-weight sparse entries must not introduce edges.
    a = a.copy(); a.eliminate_zeros()
    a = a.maximum(a.T).tocsr(); a.sort_indices()
    if connected_components(a, directed=False, return_labels=False) != 1:
        raise ValueError('Disconnected graph')
    n = a.shape[0]
    priority = priority_for(n, seed)
    mode = {'fps': 0, 'random': 1, 'midpoint': 2}[policy]
    order = priority[:count] if policy == 'random' else priority
    with tempfile.TemporaryDirectory(prefix='midpoint_bfs_') as tmp:
        src, dst = Path(tmp) / 'input', Path(tmp) / 'output'
        with src.open('wb') as f:
            np.array([n, count, mode], dtype=np.int64).tofile(f)
            a.indptr.astype(np.int64).tofile(f)
            a.indices.astype(np.int64).tofile(f)
            order.astype(np.int64).tofile(f)
        subprocess.run([str(binary()), str(src), str(dst)], check=True, capture_output=True)
        with dst.open('rb') as f:
            ids = np.fromfile(f, dtype=np.int64, count=count)
            hops = np.fromfile(f, dtype=np.int32, count=count*n).reshape(count, n).T.copy()
            assert not f.read()
    assert len(np.unique(ids)) == count
    return ids, hops


def verify_trace(a, ids, hops, seed, policy):
    """Independent Python replay from saved distances, including entire paths."""
    n = a.shape[0]
    priority = priority_for(n, seed)
    rank = np.argsort(priority)
    assert int(ids[0]) == int(priority[0])
    if policy == 'random':
        np.testing.assert_array_equal(ids, priority[:len(ids)])
    near = np.full(n, n, dtype=np.int32)
    trace = []
    for j, selected in enumerate(ids):
        if j == 0 or policy == 'random':
            row = dict(index=j, candidate=int(selected), selected=int(selected),
                       distance_before=None if j == 0 else int(near[selected]),
                       retreat=0, path=[])
        else:
            candidate = int(priority[np.argmax(near[priority])])
            distance = int(near[candidate])
            retreat = distance // 2 if policy == 'midpoint' else 0
            # Continue to an existing anchor to record which shortest path was used.
            path = [candidate]
            for _ in range(distance):
                neighbours = a.indices[a.indptr[path[-1]]:a.indptr[path[-1]+1]]
                downhill = neighbours[near[neighbours] == near[path[-1]]-1]
                assert len(downhill)
                path.append(int(downhill[np.argmin(rank[downhill])]))
            assert path[-1] in ids[:j]
            assert selected == path[retreat]
            row = dict(index=j, candidate=candidate, selected=int(selected),
                       distance_before=distance, retreat=retreat, path=path)
        near = np.minimum(near, hops[:, j])
        row['radius_after'] = int(near.max())
        trace.append(row)
    return trace


def positions(hops):
    transformed = np.log1p(np.array(hops, dtype=np.float64, order='F'))
    return np.ascontiguousarray((transformed-transformed.mean(0))/(transformed.std(0)+1e-9), dtype=np.float32)


def canonical(ids, hops, seed):
    rank = np.argsort(priority_for(hops.shape[0], seed))
    order = np.argsort(rank[ids])
    return ids[order], hops[:, order]


def coverage(a, ids, hops):
    nearest = hops.min(1)
    # SciPy's dijkstra supports multi-source min_only (shortest_path does not).
    from scipy.sparse.csgraph import dijkstra
    independent = dijkstra(a, directed=False, unweighted=True, indices=ids, min_only=True)
    np.testing.assert_array_equal(nearest, independent)
    return dict(max_hops=int(nearest.max()), mean_hops=float(nearest.mean()),
                p95_hops=float(np.quantile(nearest, .95)), within_1=float(np.mean(nearest <= 1)))
