"""Preserve the ALL13 channel definitions; verify old caches or compute new ones."""
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import networkx as nx

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
sys.path.insert(0, str(PROJECT / 'task/downstream_task'))
from data import load_graph
import legacy_hcore
import legacy_metrics

CHANNELS = ('E', 'D', 'C', 'H', 'core', 'PR', 'BC64', 'CLOSE64', 'CI1', 'CI2', 'ST', 'TRI', 'CR')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def array_hash(*values):
    h = hashlib.sha256()
    for value in values:
        value = np.ascontiguousarray(value)
        h.update(str((value.shape, value.dtype.str)).encode()); h.update(value.tobytes())
    return h.hexdigest()


def write(path, value):
    path = Path(path); tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n'); tmp.replace(path)


def prepare(dataset, output):
    root = Path(output) / dataset; root.mkdir(parents=True, exist_ok=True)
    graph, labels, masks, graph_meta = load_graph(dataset, 0)
    original = graph.structural.numpy()
    split_hash = array_hash(labels.numpy(), *(masks[k].numpy() for k in ('train', 'val', 'test')))
    code = {p.name: sha(p) for p in (HERE / 'features.py', HERE / 'legacy_hcore.py', HERE / 'legacy_metrics.py', HERE / 'metrics.cpp')}
    if (root / 'features.json').exists():
        meta = json.loads((root / 'features.json').read_text())
        assert meta['code'] == code and meta['graph_sha256'] == graph_meta['graph_sha256']
        assert meta['split_sha256'] == split_hash and sha(root / 'features.npz') == meta['file_sha256']
        with np.load(root / 'features.npz') as data:
            matrix = data['features'].copy()
        np.testing.assert_array_equal(matrix[:, :3], original)
        return graph, labels, masks, matrix, meta
    print(f'FEATURES start {dataset} nodes={graph.num_nodes}', flush=True)
    started = time.perf_counter()
    provenance = {}
    if dataset in ('Cora', 'PubMed'):
        stored = []
        for round_number in (1, 2):
            old = PROJECT / f'task/geoand/outputs/local_structure_round{round_number}_20261020/downstream/{dataset}/seed0/native'
            meta = json.loads((old / 'input.json').read_text())
            assert meta['graph_sha256'] == graph_meta['graph_sha256']
            assert sha(old / 'shared_features.npz') == meta['shared_features_sha256']
            with np.load(old / 'split.npz') as data:
                np.testing.assert_array_equal(labels.numpy(), data['labels'])
                for key in masks:
                    np.testing.assert_array_equal(masks[key].numpy(), data[key])
            with np.load(old / 'shared_features.npz') as data:
                stored.append({k: data[k].copy() for k in data.files if k not in ('positions', 'anchor_nodes')})
            provenance[str(old / 'shared_features.npz')] = sha(old / 'shared_features.npz')
            provenance[str(old / 'input.json')] = sha(old / 'input.json')
        first, second = stored
        np.testing.assert_array_equal(first['original'], original)
        np.testing.assert_array_equal(second['original'], original)
        raw = {'H': first['h_raw'], 'core': first['core_raw'], **{k: second[k + '_raw'] for k in CHANNELS[5:]}}
        metrics_meta = meta['candidate_metadata']
    else:
        # Reuse the frozen metric algorithms. Graph inputs alone determine all candidates.
        first = legacy_hcore.make_candidates(graph.edge_index.numpy(), original)
        second, metrics_meta = legacy_metrics.make_candidates(graph.edge_index.numpy(), original, Path(output) / 'metric_cache')
        raw = {'H': first['h_raw'], 'core': first['core_raw'], **{k: second[k + '_raw'] for k in CHANNELS[5:]}}
    matrix = np.column_stack([original, *[legacy_metrics.zscore(raw[key]) for key in CHANNELS[3:]]]).astype(np.float32)
    for key in ('H', 'core'):
        np.testing.assert_array_equal(matrix[:, CHANNELS.index(key)], first[key])
    for key in CHANNELS[5:]:
        np.testing.assert_array_equal(matrix[:, CHANNELS.index(key)], second[key])
    assert matrix.shape == (graph.num_nodes, 13) and np.isfinite(matrix).all()
    # Independent checks of graph semantics and deterministic descriptor identities.
    adjacency = legacy_metrics.simple_graph(graph.edge_index.numpy(), graph.num_nodes)
    g = nx.from_scipy_sparse_array(adjacency)
    cores = nx.core_number(g)
    np.testing.assert_array_equal(raw['core'], [cores[i] for i in range(graph.num_nodes)])
    triangles = nx.triangles(g)
    np.testing.assert_array_equal(raw['TRI'], [triangles[i] for i in range(graph.num_nodes)])
    degree = np.diff(adjacency.indptr)
    np.testing.assert_allclose(raw['ST'], degree / degree.sum(), rtol=1e-12, atol=1e-15)
    np.savez_compressed(root / 'features.npz', features=matrix, channels=CHANNELS,
                        **{key + '_raw': value for key, value in raw.items()})
    np.savez_compressed(root / 'evaluation_split.npz', labels=labels.numpy(), **{k: v.numpy() for k, v in masks.items()})
    write(root / 'dataset.json', graph_meta)
    meta = dict(dataset=dataset, channels=CHANNELS, graph_sha256=graph_meta['graph_sha256'],
        split_sha256=split_hash, code=code, provenance=provenance, metrics=metrics_meta,
        preparation_seconds=time.perf_counter()-started, file_sha256=sha(root / 'features.npz'),
        structural_sha256=array_hash(matrix), constant_columns=[CHANNELS[i] for i in range(13) if np.ptp(matrix[:, i]) == 0],
        independent_core_triangle_stationary_checks=True, graph_only=True)
    write(root / 'features.json', meta)
    print(f'FEATURES done {dataset} seconds={meta["preparation_seconds"]:.1f}', flush=True)
    return graph, labels, masks, matrix, meta


if __name__ == '__main__':
    import argparse
    from threadpoolctl import threadpool_limits
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--datasets', nargs='+', required=True)
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        for dataset in args.datasets:
            prepare(dataset, args.output)
