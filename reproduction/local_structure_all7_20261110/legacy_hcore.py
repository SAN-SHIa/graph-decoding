"""Fixed-three-slot ablations and graph-only H-index/coreness."""
import numpy as np
from scipy.sparse import csr_matrix

VARIANTS=('EDC','zero','E','D','C','ED','EC','DC','HDC','coreDC')

def simple_graph(edges,n):
    a=csr_matrix((np.ones(edges.shape[1],dtype=np.int8),edges),shape=(n,n))
    a.sum_duplicates();a.data[:]=1
    if np.any(a.diagonal()):raise ValueError('Representative graph has self loops; versioned repair required')
    return a.maximum(a.T).tocsr()

def h_index(a):
    degree=np.diff(a.indptr);h=np.zeros(len(degree),dtype=np.int64)
    for i in range(len(degree)):
        v=np.sort(degree[a.indices[a.indptr[i]:a.indptr[i+1]]])[::-1]
        h[i]=np.count_nonzero(v>=np.arange(1,len(v)+1))
    return h

def core_number(a):
    # Batagelj-Zaversnik degree-bin peeling, O(N+M), no dense matrix.
    degree=np.diff(a.indptr).astype(np.int64);n=len(degree)
    bins=np.bincount(degree,minlength=int(degree.max())+1)
    starts=np.zeros_like(bins);starts[1:]=np.cumsum(bins[:-1])
    nextpos=starts.copy();vertices=np.empty(n,dtype=np.int64);position=np.empty(n,dtype=np.int64)
    for v in range(n):
        position[v]=nextpos[degree[v]];vertices[position[v]]=v;nextpos[degree[v]]+=1
    for i in range(n):
        v=vertices[i]
        for u in a.indices[a.indptr[v]:a.indptr[v+1]]:
            if degree[u]>degree[v]:
                du=degree[u];pu=position[u];pw=starts[du];w=vertices[pw]
                if u!=w:
                    vertices[pu]=w;vertices[pw]=u;position[u]=pw;position[w]=pu
                starts[du]+=1;degree[u]-=1
    return degree

def zscore(values):
    v=np.asarray(values,dtype=np.float64)
    return np.asarray((v-v.mean())/(v.std()+1e-9),dtype=np.float32)

def make_candidates(edges,original):
    original=np.asarray(original,dtype=np.float32);assert original.shape[1]==3
    a=simple_graph(edges,len(original));h=h_index(a);core=core_number(a)
    return dict(original=original.copy(),h_raw=h,core_raw=core,H=zscore(h),core=zscore(core))

def select(candidates,variant):
    if variant not in VARIANTS:raise ValueError(variant)
    x=candidates['original'].copy()
    if variant=='HDC':x[:,0]=candidates['H']
    elif variant=='coreDC':x[:,0]=candidates['core']
    else:
        for i,name in enumerate('EDC'):
            if name not in variant:x[:,i]=0
    assert x.shape==(len(candidates['original']),3) and np.isfinite(x).all()
    return x
