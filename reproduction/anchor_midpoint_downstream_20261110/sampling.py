"""Midpoint sampler using the original downstream numerical preprocessing."""
import importlib.util
from pathlib import Path
import time
import hashlib
import numpy as np
import torch

HERE = Path(__file__).resolve().parent

def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod

legacy = module('mid_downstream_legacy', HERE.parent/'anchor_fps_20261028/core.py')
midpoint = module('mid_downstream_sampler', HERE.parent/'anchor_midpoint_fps_20261110/core.py')
adjacency = legacy.adjacency
positions_from_hops = legacy.positions_from_hops


def prepare(graph, seed, count, policy):
    if policy in ('random', 'fps'):
        # Preserve the previous baseline inputs bit for bit, including layout.
        return legacy.prepare(graph, seed, count, policy)
    if policy != 'midpoint': raise ValueError(policy)
    started = time.perf_counter()
    a = adjacency(graph).maximum(adjacency(graph).T).tocsr()
    ids, hops = midpoint.select(a, count, seed, policy)
    trace = midpoint.verify_trace(a, ids, hops, seed, policy)
    # Legacy stacks distance vectors into a C-contiguous N x M array.
    hops = np.ascontiguousarray(hops)
    pos = positions_from_hops(hops)
    cov = midpoint.coverage(a, ids, hops)
    info = dict(policy=policy, anchor_seed=seed, landmarks=count, landmark_nodes=ids.tolist(),
        distance='exact_unweighted_graph_shortest_path', normalization='log1p_then_graph_column_zscore',
        position_sha256=hashlib.sha256(pos.tobytes()).hexdigest(),
        raw_hops_sha256=hashlib.sha256(hops.tobytes()).hexdigest(),
        max_nearest_anchor_hops=cov['max_hops'], mean_nearest_anchor_hops=cov['mean_hops'],
        coverage_radius_history=[t['radius_after'] for t in trace],
        preprocessing_seconds=time.perf_counter()-started,
        tie_rule='first_in_seeded_full_random_permutation', column_order='selection_order',
        retreat_rule='floor(distance/2)_toward_nearest_anchor', selection_trace=trace,
        moved_selections=sum(t['retreat'] > 0 for t in trace),
        binary_sha256=hashlib.sha256(midpoint.binary().read_bytes()).hexdigest())
    return torch.from_numpy(pos), hops, info
