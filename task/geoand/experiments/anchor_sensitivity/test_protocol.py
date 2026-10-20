"""Protect sampling equivalence, held-out supervision and original optimizer behavior."""
import tempfile
import unittest
from pathlib import Path
import numpy as np
import torch
from scipy.sparse import csr_matrix
import run as study
from geoand.training.features import landmark_features
from geoand.training.loop import run_position_training

class ProtocolTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        study.initialize_worker(1)
        n=64
        a=np.arange(n)
        edges=np.stack((np.concatenate((a,(a+1)%n)),np.concatenate(((a+1)%n,a))))
        cls.edges=torch.tensor(edges,dtype=torch.long)
        cls.n=n

    def test_cached_prefixes_are_exact_original_features(self):
        for seed in (0,1,2):
            whole,meta=landmark_features(self.edges,self.n,64,seed)
            for m in (1,8,17,32,64):
                original,small=landmark_features(self.edges,self.n,m,seed)
                np.testing.assert_array_equal(small['landmark_nodes'],meta['landmark_nodes'][:m])
                np.testing.assert_array_equal(original.numpy(),whole[:,:m].numpy())
        self.assertEqual(study.count_for('sqrt',5000),70)
        self.assertEqual(study.count_for('sqrt',2490),49)
        self.assertEqual(study.count_for('1000',64),64)

    def test_original_test_nodes_are_preserved(self):
        original=torch.randperm(64,generator=torch.Generator().manual_seed(4))[:int(.7*64)]
        split=study.split_indices(64,original)
        self.assertEqual(set(split['test'].tolist()),set(range(64))-set(original.tolist()))
        self.assertEqual(set(split['train'].tolist())|set(split['val'].tolist()),set(original.tolist()))

    def test_training_matches_original_and_ignores_heldout_coordinates(self):
        rng=np.random.RandomState(9)
        x=rng.normal(size=(64,2))
        density=torch.tensor(rng.normal(size=(64,3)),dtype=torch.float32)
        base=torch.tensor([2,64],dtype=torch.float32).repeat(64,1)
        fields=torch.cat((base,density),1)
        split=study.split_indices(64,torch.arange(int(.7*64)))
        p,_=landmark_features(self.edges,64,8,3)
        rec,state,history,stats=study.fit_geometry(x,fields,self.edges,p,split,3,2,'cpu')
        adjacency=csr_matrix((np.ones(self.edges.shape[1])/64,self.edges.numpy()),shape=(64,64))
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'training.csv'
            run_position_training(64,x,split['train'],self.edges,'TEST',{'epochs':2,'lr':.002},3,'cpu',8,
                                  path,{},True,architecture='bc_skip',density=density,A=adjacency)
            old=torch.load(path.with_suffix('.pt'),weights_only=True)['model_state_dict']
            for key in state:
                torch.testing.assert_close(state[key],old[key],rtol=0,atol=0)
            with np.load(path.with_suffix('.npz')) as saved:
                np.testing.assert_array_equal(rec,saved['reconstruction'])
        changed=x.copy()
        changed[torch.cat((split['val'],split['test'])).numpy()]+=1000
        rec2,state2,history2,_=study.fit_geometry(changed,fields,self.edges,p,split,3,2,'cpu')
        np.testing.assert_array_equal(rec,rec2)
        self.assertEqual(history,history2)
        for key in state:
            torch.testing.assert_close(state[key],state2[key],rtol=0,atol=0)

if __name__=='__main__':
    unittest.main()
