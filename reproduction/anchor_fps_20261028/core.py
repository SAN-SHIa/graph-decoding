"""Graph-only FPS singleton anchors, with the unchanged positional preprocessing."""
import hashlib
import time
import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import shortest_path
import torch


def adjacency(graph):
    edges=graph.edge_index.cpu().numpy()
    a=sp.csr_matrix((np.ones(edges.shape[1]),edges),shape=(graph.num_nodes,graph.num_nodes))
    a.sum_duplicates(); a.sort_indices()
    return a


def select_fps(a,count,seed):
    n=a.shape[0]
    if count<1 or count>n or a.shape!=(n,n):
        raise ValueError('Invalid anchor budget/adjacency')
    priority=np.random.RandomState(seed).choice(n,n,replace=False)
    nearest=np.full(n,np.inf)
    chosen=np.zeros(n,dtype=bool)
    anchors=[]; distances=[]; radii=[]
    current=int(priority[0])
    for _ in range(count):
        d=shortest_path(a,directed=False,unweighted=True,indices=current)
        if not np.isfinite(d).all():
            raise ValueError('FPS requires a connected graph')
        anchors.append(current); distances.append(d.astype(np.int32))
        chosen[current]=True
        nearest=np.minimum(nearest,d)
        radii.append(float(nearest.max()))
        score=nearest.copy(); score[chosen]=-1
        current=int(priority[np.argmax(score[priority])])
    return np.asarray(anchors,dtype=np.int64),np.stack(distances,axis=1),radii


def positions_from_hops(hops):
    transformed=np.log1p(hops.astype(np.float64))
    transformed=(transformed-transformed.mean(0))/(transformed.std(0)+1e-9)
    return np.ascontiguousarray(transformed,dtype=np.float32)


def prepare(graph,seed,count,policy):
    start=time.perf_counter(); a=adjacency(graph)
    if policy=='fps':
        anchors,hops,radii=select_fps(a,count,seed)
    elif policy=='random':
        anchors=np.random.RandomState(seed).choice(graph.num_nodes,count,replace=False)
        raw=shortest_path(a,directed=False,unweighted=True,indices=anchors).T
        if not np.isfinite(raw).all():
            raise ValueError('Connected graph required')
        hops=raw.astype(np.int32)
        radii=None
    else:
        raise ValueError(policy)
    positions=positions_from_hops(hops)
    nearest=hops.min(1)
    meta=dict(policy=policy,anchor_seed=seed,landmarks=count,landmark_nodes=anchors.tolist(),
              distance='exact_unweighted_graph_shortest_path',normalization='log1p_then_graph_column_zscore',
              position_sha256=hashlib.sha256(positions.tobytes()).hexdigest(),
              raw_hops_sha256=hashlib.sha256(hops.tobytes()).hexdigest(),
              max_nearest_anchor_hops=int(nearest.max()),mean_nearest_anchor_hops=float(nearest.mean()),
              coverage_radius_history=radii,preprocessing_seconds=time.perf_counter()-start,
              tie_rule='first_in_seeded_full_random_permutation' if policy=='fps' else None)
    return torch.from_numpy(positions),hops,meta
