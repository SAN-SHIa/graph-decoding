"""Independent small-graph checks and exact replay of prior ALL13 features."""
from pathlib import Path
import sys
import unittest

import networkx as nx
import numpy as np
import torch

from features import legacy_metrics, legacy_hcore, prepare, PROJECT


class ProtocolTests(unittest.TestCase):
    def test_metrics_against_independent_graph_algorithms(self):
        graphs=[nx.path_graph(7),nx.cycle_graph(7),nx.complete_graph(6),nx.wheel_graph(7)]
        for seed in range(12):
            graph=nx.gnp_random_graph(8,.24,seed=seed)
            graph.add_edges_from((i,i+1) for i in range(7))
            graphs.append(graph)
        for graph in graphs:
            n=len(graph)
            a=nx.to_scipy_sparse_array(graph, nodelist=range(n), dtype=np.int8, format='csr')
            raw,meta=legacy_metrics.raw_metrics(a,sources=np.arange(n))
            for key,values in [('PR',nx.pagerank(graph,alpha=.85,tol=1e-13,max_iter=10000)),
                               ('BC64',nx.betweenness_centrality(graph)),('CLOSE64',nx.closeness_centrality(graph)),
                               ('TRI',nx.triangles(graph))]:
                np.testing.assert_allclose(raw[key],[values[i] for i in range(n)],rtol=1e-8,atol=1e-10)
            for radius in (1,2):
                expected=[(graph.degree(i)-1)*sum(graph.degree(j)-1 for j,d in nx.single_source_shortest_path_length(graph,i,cutoff=radius).items() if d==radius) for i in range(n)]
                np.testing.assert_array_equal(raw['CI'+str(radius)],expected)
            cores=nx.core_number(graph)
            np.testing.assert_array_equal(legacy_hcore.core_number(a),[cores[i] for i in range(n)])
            # Brute force all simple cycles, canonicalized independently.
            cycles=set()
            for cycle in nx.simple_cycles(graph.to_directed()):
                if len(cycle)<3:continue
                at=cycle.index(min(cycle));cycle=cycle[at:]+cycle[:at]
                cycles.add(min(tuple(cycle),tuple([cycle[0]]+list(reversed(cycle[1:])))))
            chosen=set()
            for node in range(n):
                found=[c for c in cycles if node in c]
                if found:chosen.update(c for c in found if len(c)==min(map(len,found)))
            cooccur=np.zeros((n,n))
            for cycle in chosen:
                cooccur[np.ix_(cycle,cycle)]+=1
            counts=np.diag(cooccur)
            expected=np.divide(cooccur,counts[None,:],out=np.zeros_like(cooccur),where=counts[None,:]>0).sum(1)
            np.testing.assert_allclose(raw['CR'],expected,rtol=0,atol=1e-12)

    def test_prior_features_replay_and_all_seven_shapes(self):
        for dataset in ('Cora','CiteSeer','PubMed','Photo','Computers','CS','Physics'):
            graph,labels,masks,matrix,meta=prepare(dataset,PROJECT/'task/downstream_task/outputs/local_structure_all7_features_v2_20261110')
            self.assertEqual(matrix.shape,(graph.num_nodes,13))
            self.assertTrue(np.isfinite(matrix).all())
            if dataset in ('Cora','PubMed'):
                path=PROJECT/f'task/geoand/outputs/local_structure_all_20261109/downstream/{dataset}/seed0/native/structural13.npz'
                with np.load(path) as data:
                    np.testing.assert_array_equal(matrix,data['features'])

    def test_optimized_enumerator_replays_historical_raw_metrics(self):
        from data import load_graph
        for dataset in ('Cora','PubMed'):
            graph,*_=load_graph(dataset,0)
            adjacency=legacy_metrics.simple_graph(graph.edge_index.numpy(),graph.num_nodes)
            raw,meta=legacy_metrics.raw_metrics(adjacency)
            path=PROJECT/f'task/geoand/outputs/local_structure_round2_20261020/downstream/{dataset}/seed0/native/shared_features.npz'
            with np.load(path) as saved:
                for key in legacy_metrics.KEYS:
                    np.testing.assert_array_equal(raw[key],saved[key+'_raw'])


if __name__=='__main__':
    torch.set_num_threads(1)
    unittest.main(verbosity=2)
