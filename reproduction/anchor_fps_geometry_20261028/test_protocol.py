from pathlib import Path
import sys
import unittest
import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import shortest_path
import torch
from types import SimpleNamespace
from run import anchor,fast,landmark_features,numpy_dg,evaluate,dG,independent_gpu_hops


class ProtocolTest(unittest.TestCase):
    def test_exact_bfs_against_scipy_random_graphs(self):
        for seed in range(4):
            rng=np.random.RandomState(seed);n=53
            a=(rng.rand(n,n)<.08).astype(float)
            a[np.arange(n-1),np.arange(1,n)]=1
            a=np.maximum(a,a.T);np.fill_diagonal(a,0)
            a=sp.csr_matrix(a);edges=torch.from_numpy(np.stack(a.nonzero()))
            reference=shortest_path(a,directed=False,unweighted=True)
            for policy in ('fps','random'):
                ids,hops=fast.compute(a,seed,20,policy)
                np.testing.assert_array_equal(hops,reference[:,ids])
                p,raw,info=fast.prepare(edges,n,20,seed,policy)
                np.testing.assert_array_equal(hops,raw)
                if policy=='fps':
                    previous,old_hops,radii=anchor.select_fps(a,20,seed)
                    np.testing.assert_array_equal(ids,previous);np.testing.assert_array_equal(hops,old_hops)
                    self.assertEqual(radii,info['coverage_radius_history'])
                else:
                    old,meta=landmark_features(edges,n,20,seed)
                    np.testing.assert_array_equal(old.numpy(),p.numpy())
                    self.assertEqual(info['landmark_nodes'],meta['landmark_nodes'])

    def test_directed_edges_use_undirected_union(self):
        edges=torch.tensor([[0,1,2,3],[1,2,3,4]])
        for policy in ('fps','random'):
            position,hops,info=fast.prepare(edges,5,4,0,policy)
            reference=shortest_path(fast.symmetric_adjacency(edges,5),directed=False,unweighted=True)
            np.testing.assert_array_equal(hops,reference[:,info['landmark_nodes']])

    def test_independent_geometry_metrics(self):
        rng=np.random.RandomState(0);x=rng.normal(size=(100,2)).astype(np.float32)
        rotation=np.array([[0.,-1.],[1.,0.]])
        pred=(x@rotation).astype(np.float32)
        indices={'train':torch.arange(60),'val':torch.arange(60,70),'test':torch.arange(70,100)}
        self.assertLess(max(evaluate(x,pred,indices).values()),1e-10)
        for _ in range(5):
            y=rng.normal(size=x.shape).astype(np.float32)
            np.testing.assert_allclose(numpy_dg(x,y),float(dG(torch.from_numpy(x),torch.from_numpy(y))),rtol=1e-5,atol=1e-7)

    @unittest.skipUnless(torch.cuda.is_available(),'CUDA required')
    def test_independent_gpu_bfs_against_scipy(self):
        for seed in range(4):
            rng=np.random.RandomState(seed);n=97
            a=(rng.rand(n,n)<.025).astype(float)
            a[np.arange(n-1),np.arange(1,n)]=1
            a=sp.csr_matrix(a)
            ids=rng.choice(n,20,replace=False)
            expected=shortest_path(a,directed=False,unweighted=True,indices=ids).T
            got=independent_gpu_hops(a,ids,'cuda:1')
            np.testing.assert_array_equal(expected,got)


if __name__=='__main__':
    torch.set_num_threads(1);unittest.main(verbosity=2)
