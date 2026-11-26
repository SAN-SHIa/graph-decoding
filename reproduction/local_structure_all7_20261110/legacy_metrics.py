"""Other candidates on the exact unweighted simple union graph."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time
import fcntl
import numpy as np
from scipy.sparse import csr_matrix

HERE=Path(__file__).resolve().parent
VARIANTS=('EDC','PRDC','BC64DC','CLOSE64DC','CI1DC','CI2DC','STDC','EDTRI','CRDC')
NAMES={'EDC':'[Eigenvector Centrality, Degree, Clustering Coefficient]',
'PRDC':'[Degree, Clustering Coefficient, PageRank]',
'BC64DC':'[Degree, Clustering Coefficient, Approximate Betweenness (64 sources)]',
'CLOSE64DC':'[Degree, Clustering Coefficient, Approximate Closeness (64 landmarks)]',
'CI1DC':'[Degree, Clustering Coefficient, Collective Influence (radius 1)]',
'CI2DC':'[Degree, Clustering Coefficient, Collective Influence (radius 2)]',
'STDC':'[Degree, Clustering Coefficient, Stationary Distribution (undirected)]',
'EDTRI':'[Eigenvector Centrality, Degree, Triangle Count]',
'CRDC':'[Degree, Clustering Coefficient, Cycle Ratio]'}
KEYS=('PR','ST','TRI','BC64','CLOSE64','CI1','CI2','CR')

def simple_graph(edges,n):
    a=csr_matrix((np.ones(edges.shape[1],dtype=np.int8),edges),shape=(n,n));a.sum_duplicates()
    assert a.nnz==edges.shape[1] and not np.any(a.diagonal())
    a.data[:]=1;a=a.maximum(a.T).tocsr();a.sort_indices();return a

def zscore(values):
    v=np.asarray(values,dtype=np.float64);return np.asarray((v-v.mean())/(v.std()+1e-9),dtype=np.float32)

def binary():
    digest=hashlib.sha256((HERE/'metrics.cpp').read_bytes()).hexdigest()
    p=Path(tempfile.gettempdir())/('geoand_round2_metrics_'+digest[:16])
    if not p.exists():
        tmp=p.with_suffix('.'+str(os.getpid()))
        subprocess.run(['g++','-O3','-std=c++17',str(HERE/'metrics.cpp'),'-o',str(tmp)],check=True)
        tmp.replace(p)
    return p

def raw_metrics(a,sources=None):
    n=a.shape[0];sources=np.random.RandomState(20261020).choice(n,min(64,n),replace=False) if sources is None else np.asarray(sources)
    with tempfile.TemporaryDirectory(prefix='geoand_metrics_') as temp:
        inp=Path(temp)/'input.bin';out=Path(temp)/'output.bin'
        with inp.open('wb') as f:
            np.array([n,a.nnz,len(sources)],dtype=np.int64).tofile(f)
            a.indptr.astype(np.int64).tofile(f);a.indices.astype(np.int32).tofile(f);sources.astype(np.int32).tofile(f)
        start=time.perf_counter();r=subprocess.run([str(binary()),str(inp),str(out)],capture_output=True,text=True,timeout=900)
        if r.returncode:raise RuntimeError('Metrics computation failed: '+r.stderr)
        with out.open('rb') as f:
            values=np.fromfile(f,dtype=np.float64,count=n*8).reshape(8,n)
            timings=np.fromfile(f,dtype=np.float64,count=5);count=int(np.fromfile(f,dtype=np.int64,count=1)[0])
        assert np.isfinite(values).all() and np.all(values>=0)
        meta=dict(total_seconds=time.perf_counter()-start,cpp_stage_seconds=dict(zip(['pagerank_stationary','triangles','sampled_bc_closeness','collective_influence','cycle_ratio'],timings.tolist())),
            source_nodes=sources.tolist(),approximation_seed=20261020,source_count=len(sources),pagerank_alpha=.85,
            exact_cycle_ratio=True,distinct_longer_cycles=count,triangle_nodes=int(np.count_nonzero(values[2])),nodes=n,
            union_edges=a.nnz//2,binary_source_sha256=hashlib.sha256((HERE/'metrics.cpp').read_bytes()).hexdigest())
    return dict(zip(KEYS,values)),meta

def make_candidates(edges,original,cache_root):
    original=np.asarray(original,dtype=np.float32);n=len(original);a=simple_graph(edges,n)
    h=hashlib.sha256();h.update(a.indptr.tobytes());h.update(a.indices.tobytes());key=h.hexdigest()
    root=Path(cache_root);root.mkdir(parents=True,exist_ok=True);file=root/(key+'.npz');info=root/(key+'.json')
    with (root/(key+'.lock')).open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if file.exists() and info.exists():
            meta=json.loads(info.read_text());assert meta['binary_source_sha256']==hashlib.sha256((HERE/'metrics.cpp').read_bytes()).hexdigest()
            assert meta['features_sha256']==hashlib.sha256(file.read_bytes()).hexdigest()
            with np.load(file) as saved:raw={k:saved[k].copy() for k in KEYS}
        else:
            raw,meta=raw_metrics(a);temp=file.with_suffix('.tmp.npz');np.savez_compressed(temp,**raw);temp.replace(file)
            meta.update(union_sha256=key,features_sha256=hashlib.sha256(file.read_bytes()).hexdigest());info.write_text(json.dumps(meta,indent=2))
    candidates=dict(original=original.copy())
    for k,v in raw.items():candidates[k+'_raw']=v;candidates[k]=zscore(v)
    candidates['approximation_sources']=np.asarray(meta['source_nodes'],dtype=np.int64)
    return candidates,meta

def select(candidates,variant):
    x=candidates['original'].copy()
    if variant=='EDC':return x
    if variant=='EDTRI':x[:,2]=candidates['TRI']
    else:
        key={'PRDC':'PR','BC64DC':'BC64','CLOSE64DC':'CLOSE64','CI1DC':'CI1','CI2DC':'CI2','STDC':'ST','CRDC':'CR'}[variant]
        x[:,0]=candidates[key]
    assert np.isfinite(x).all();return x

