"""Numerically exact graph distances via compiled CSR BFS, no target coordinates."""
import hashlib
from pathlib import Path
import subprocess
import tempfile
import time
import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components
import torch

HERE=Path(__file__).resolve().parent


def binary():
    source=HERE/'exact_bfs.cpp'
    digest=hashlib.sha256(source.read_bytes()).hexdigest()
    target=Path(tempfile.gettempdir())/('geoand_exact_fps_'+digest[:20])
    if not target.exists():
        with tempfile.TemporaryDirectory(prefix='geoand_bfs_build_') as tmp:
            compiled=Path(tmp)/'bfs'
            subprocess.run(['g++','-O3','-std=c++17',str(source),'-o',str(compiled)],check=True,capture_output=True)
            # Atomic publish: concurrent compilers produce identical executable semantics.
            import shutil
            staged=Path(tmp)/'ready';shutil.copy2(compiled,staged);staged.replace(target)
    return target


def symmetric_adjacency(edges,n):
    e=edges.cpu().numpy()
    a=sp.csr_matrix((np.ones(e.shape[1]),e),shape=(n,n))
    a=a.maximum(a.T).tocsr();a.sort_indices()
    return a


def compute(a,seed,m,policy):
    n=a.shape[0]
    order=np.random.RandomState(seed).choice(n,n if policy=='fps' else m,replace=False)
    mode=0 if policy=='fps' else 1
    with tempfile.TemporaryDirectory(prefix='geoand_exact_bfs_') as tmp:
        src=Path(tmp)/'input';dst=Path(tmp)/'output'
        with src.open('wb') as f:
            np.array([n,m,mode],dtype=np.int64).tofile(f)
            a.indptr.astype(np.int64).tofile(f);a.indices.astype(np.int64).tofile(f);order.astype(np.int64).tofile(f)
        subprocess.run([str(binary()),str(src),str(dst)],check=True,capture_output=True)
        with dst.open('rb') as f:
            ids=np.fromfile(f,dtype=np.int64,count=m)
            distances=np.fromfile(f,dtype=np.int32,count=m*n).reshape(m,n).T.copy()
    return ids,distances


def prepare(edges,n,m,seed,policy):
    if policy not in ('fps','random') or not 1<=m<=n:raise ValueError('Invalid selection/budget')
    start=time.perf_counter();a=symmetric_adjacency(edges,n)
    if connected_components(a,directed=False,return_labels=False)!=1:raise ValueError('Disconnected graph')
    ids,hops=compute(a,seed,m,policy)
    # Legacy shortest_path(...).T is Fortran contiguous. Preserve its reduction
    # order so standardized float32 features replay exactly even near zero.
    transformed=np.log1p(np.array(hops,dtype=np.float64,order='F'))
    positions=np.ascontiguousarray((transformed-transformed.mean(0))/(transformed.std(0)+1e-9),dtype=np.float32)
    nearest=hops.min(1)
    radii=np.minimum.accumulate(hops,axis=1).max(0).astype(float).tolist() if policy=='fps' else None
    info=dict(policy=policy,anchor_seed=seed,landmarks=m,landmark_nodes=ids.tolist(),
              distance='exact_unweighted_undirected_graph_shortest_path',normalization='log1p_then_graph_column_zscore',
              position_sha256=hashlib.sha256(positions.tobytes()).hexdigest(),raw_hops_sha256=hashlib.sha256(hops.tobytes()).hexdigest(),
              max_nearest_anchor_hops=int(nearest.max()),mean_nearest_anchor_hops=float(nearest.mean()),
              coverage_radius_history=radii,preprocessing_seconds=time.perf_counter()-start,
              tie_rule='first_in_seeded_full_random_permutation' if policy=='fps' else None,
              implementation='exact_CSR_BFS',binary_sha256=hashlib.sha256(binary().read_bytes()).hexdigest())
    return torch.from_numpy(positions),hops,info
