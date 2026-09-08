"""Checks for paired initialization, supervision isolation, and geometry metrics."""
import importlib.util
from pathlib import Path
import sys
import unittest

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
from torch_geometric.data import Data

from downstream_task.models import make_model
from geometry_task.protocol import (GraphInputs, EdgeSampler, dg_loss, evaluate,
                                   fit_encoder, prepare_graph, coordinates)


class ProtocolTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)
        cls.x = coordinates('moon', 60, 0)
        cls.graph, cls.train, _ = prepare_graph(cls.x, 'knn', 8, 5, 2.7, 0, .7, 'cpu')

    def test_original_model_forward_and_dg_gradient(self):
        source_path = Path(__file__).resolve().parents[1]/'src/utils/model.py'
        spec=importlib.util.spec_from_file_location('original_geometry_model', source_path)
        original=importlib.util.module_from_spec(spec)
        spec.loader.exec_module(original)
        torch.manual_seed(7)
        old=original.GraphSAGE_SimpleScale().eval()
        torch.manual_seed(7)
        new=make_model('ours', self.graph, dim=2).eval()
        data=Data(x=torch.cat((self.graph.base,self.graph.structural),1), edge_index=self.graph.edge_index)
        torch.testing.assert_close(old(data), new(self.graph), rtol=0, atol=0)
        for key, value in old.state_dict().items():
            torch.testing.assert_close(value,new.state_dict()[key],rtol=0,atol=0)
        target=torch.randn(30,2,dtype=torch.float64)
        pred=torch.randn(30,2,dtype=torch.float64,requires_grad=True)
        a=original.dG(target,pred)
        ga=torch.autograd.grad(a,pred)[0]
        b=dg_loss(pred,target)
        gb=torch.autograd.grad(b,pred)[0]
        torch.testing.assert_close(a,b,rtol=1e-12,atol=1e-12)
        torch.testing.assert_close(ga,gb,rtol=1e-10,atol=1e-10)

    def test_edges_inputs_and_splits(self):
        g=self.graph
        pairs=set(map(tuple,g.edge_index.T.tolist()))
        self.assertTrue(all((v,u) in pairs and u!=v for u,v in pairs))
        self.assertEqual(set(GraphInputs.__dataclass_fields__),{'base','structural','edge_index','degree'})
        np.testing.assert_allclose(g.structural.mean(0),0,atol=2e-7)
        self.assertEqual(int(self.train.sum()),42)
        sampler=EdgeSampler(g,8)
        for _ in range(3):
            pos,neg=sampler.sample(100)
            self.assertEqual(pos.shape,neg.shape)
            self.assertTrue(all(tuple(e) in pairs for e in pos.T.tolist()))
            self.assertTrue(all(u!=v and (u,v) not in pairs for u,v in neg.T.tolist()))

    def test_similarity_calibration_uses_only_train_coordinates(self):
        rng=np.random.RandomState(10)
        x=rng.normal(size=(80,2))
        train=np.arange(80)<50
        q=np.array([[0.,-1.],[1.,0.]])
        z=3*x@q+np.array([10.,-4.])
        metrics,alignment,rigid,similarity=evaluate(z,x,train)
        self.assertLess(metrics['test_similarity_nmse'],1e-25)
        changed=x.copy(); changed[~train]+=100
        _,other,other_rigid,other_similarity=evaluate(z,changed,train)
        self.assertEqual(alignment,other)
        np.testing.assert_array_equal(rigid,other_rigid)
        np.testing.assert_array_equal(similarity,other_similarity)
        collapsed=evaluate(np.ones_like(x),x,train)[0]
        self.assertTrue(np.isfinite(list(collapsed.values())).all())
        self.assertGreater(collapsed['test_similarity_nmse'],.9)

    def test_both_objectives_share_initialization_and_edge_rejects_coordinates(self):
        supervision=(torch.from_numpy(np.flatnonzero(self.train)),torch.from_numpy(self.x[self.train]))
        for method in ['ours','sage','gat']:
            with self.subTest(method=method):
                z1,_,d1=fit_encoder(self.graph,method,'dg',4,3,.002,100,'cpu',supervision)
                z2,_,d2=fit_encoder(self.graph,method,'edge',4,3,.002,100,'cpu')
                self.assertEqual(d1['initial_state_sha256'],d2['initial_state_sha256'])
                self.assertEqual(z1.shape,z2.shape)
                self.assertFalse(d2['coordinate_supervision'])
        with self.assertRaises(ValueError):
            fit_encoder(self.graph,'ours','edge',4,3,.002,100,'cpu',supervision)


if __name__=='__main__':
    unittest.main()
