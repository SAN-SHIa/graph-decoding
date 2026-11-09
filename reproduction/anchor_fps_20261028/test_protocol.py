from pathlib import Path
import sys
import unittest
import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import shortest_path
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[1]/'task/downstream_task'))
from data import GraphInputs,load_graph
from models.improvements import landmark_positions
from core import prepare,select_fps,adjacency


def path_graph(n=9):
    source=np.arange(n-1); target=source+1
    edge=torch.from_numpy(np.stack((np.r_[source,target],np.r_[target,source])))
    return GraphInputs(torch.ones(n,2),torch.zeros(n,3),edge,torch.bincount(edge[0],minlength=n))


class ProtocolTest(unittest.TestCase):
    def test_fps_greedy_oracle(self):
        graph=path_graph(); a=adjacency(graph)
        all_distances=shortest_path(a,directed=False,unweighted=True)
        for seed in range(5):
            anchors,hops,radii=select_fps(a,9,seed)
            priority=np.random.RandomState(seed).choice(9,9,replace=False)
            expected=[int(priority[0])]
            for _ in range(8):
                score=all_distances[:,expected].min(1)
                score[expected]=-1
                expected.append(int(priority[np.argmax(score[priority])]))
            np.testing.assert_array_equal(anchors,expected)
            np.testing.assert_array_equal(hops,all_distances[:,anchors])
            self.assertTrue(np.all(np.diff(radii)<=0))
            self.assertEqual(len(set(anchors)),9)
            self.assertEqual(radii[-1],0)

    def test_random_exact_and_same_first(self):
        graph=path_graph()
        for seed in range(3):
            expected,meta=landmark_positions(graph,seed,4)
            position,hops,info=prepare(graph,seed,4,'random')
            np.testing.assert_array_equal(position.numpy(),expected.numpy())
            self.assertEqual(info['landmark_nodes'],meta['landmark_nodes'])
            fps,_,_=select_fps(adjacency(graph),4,seed)
            self.assertEqual(fps[0],info['landmark_nodes'][0])

    def test_connectedness_and_budget(self):
        with self.assertRaises(ValueError): select_fps(sp.eye(4,format='csr'),2,0)
        with self.assertRaises(ValueError): select_fps(adjacency(path_graph()),10,0)

    def test_cora_random_numerical_replay(self):
        graph,*_=load_graph('Cora',0)
        expected,meta=landmark_positions(graph,0,500)
        position,_,info=prepare(graph,0,500,'random')
        np.testing.assert_array_equal(position.numpy(),expected.numpy())
        self.assertEqual(meta['position_sha256'],info['position_sha256'])

    def test_preprocessing_preserves_training_rng(self):
        torch.manual_seed(27); np.random.seed(27)
        numpy_state=np.random.get_state(); torch_state=torch.get_rng_state().clone()
        prepare(path_graph(),0,4,'fps')
        after=np.random.get_state()
        np.testing.assert_array_equal(numpy_state[1],after[1])
        self.assertEqual(numpy_state[2:],after[2:])
        torch.testing.assert_close(torch_state,torch.get_rng_state(),rtol=0,atol=0)


if __name__=='__main__':
    torch.set_num_threads(1)
    unittest.main(verbosity=2)
