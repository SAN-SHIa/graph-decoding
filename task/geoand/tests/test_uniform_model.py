"""Verify one complete block per GraphSAGE layer in the approved architecture."""
from pathlib import Path
import logging
import sys
import unittest
from unittest.mock import patch

import numpy as np
import torch
from scipy.sparse import csr_matrix
from torch_geometric.data import Data
from torch_geometric.nn import SAGEConv

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import geoand.cli as cli
import geoand.training.loop as loop
from geoand.training import data as tdata
from geoand.runtime import logging as rtlog
from geoand.models import GraphSAGE_UniformScale


class UniformTests(unittest.TestCase):
    DEPTHS = (1,2,3,4,5,6,8,10)

    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(18)
        self.edges = torch.tensor([[0,1,2,3,1,2,3,0],[1,2,3,0,0,1,2,3]])
        self.data = Data(x=torch.randn(4,5), edge_index=self.edges)

    def test_actual_graph_gate_and_dropout_calls_equal_depth_and_all_gradients_exist(self):
        for mode in GraphSAGE_UniformScale.INPUT_DIMS:
            for depth in self.DEPTHS:
                with self.subTest(mode=mode, depth=depth):
                    net = GraphSAGE_UniformScale(mode, depth)
                    calls = dict(conv=0, scale=0, dropout=0)
                    handles = []
                    def record(kind):
                        def hook(module, args, output):
                            calls[kind] += 1
                        return hook
                    for block in net.blocks:
                        for kind, module in [('conv',block.conv),('scale',block.scale),('dropout',block.dropout)]:
                            handles.append(module.register_forward_hook(record(kind)))
                    pred, scales = net(self.data, return_scales=True)
                    self.assertEqual(calls, dict(conv=depth,scale=depth,dropout=depth))
                    self.assertEqual(net.num_scale_branches, depth)
                    self.assertEqual(net.num_dropout_sites, depth)
                    self.assertEqual(len(scales), depth)
                    self.assertEqual(tuple(pred.shape),(4,2))
                    self.assertTrue(all(tuple(scale.shape)==(4,128) for scale in scales))
                    pred.square().sum().backward()
                    for name, parameter in net.named_parameters():
                        self.assertIsNotNone(parameter.grad,name)
                        self.assertTrue(torch.isfinite(parameter.grad).all(),name)
                    for handle in handles:
                        handle.remove()

    def test_head_has_only_three_linears_and_parameter_count_matches_blocks(self):
        for depth in self.DEPTHS:
            net = GraphSAGE_UniformScale('global_local', depth)
            self.assertEqual(sum(isinstance(m,SAGEConv) for m in net.modules()),depth)
            head_linears=[m for m in net.output_mlp if isinstance(m,torch.nn.Linear)]
            self.assertEqual([(m.in_features,m.out_features) for m in head_linears],[(128,64),(64,32),(32,2)])
            self.assertFalse(any(isinstance(m,(SAGEConv,torch.nn.Dropout)) for m in net.output_mlp.modules()))
            self.assertEqual(sum(p.numel() for p in net.parameters()),12322+(depth-1)*33408)

    def test_common_prefix_head_and_initial_rng_are_depth_independent(self):
        torch.manual_seed(12)
        deepest=GraphSAGE_UniformScale('global_local',10)
        rng=torch.get_rng_state().clone()
        for depth in self.DEPTHS:
            torch.manual_seed(12)
            model=GraphSAGE_UniformScale('global_local',depth)
            torch.testing.assert_close(torch.get_rng_state(),rng,rtol=0,atol=0)
            for name,value in model.state_dict().items():
                torch.testing.assert_close(value,deepest.state_dict()[name],rtol=0,atol=0)

    def test_eval_disables_dropout_and_zero_probability_disables_every_site(self):
        model=GraphSAGE_UniformScale(num_layers=5)
        self.assertFalse(torch.equal(model(self.data),model(self.data)))
        model.eval()
        torch.testing.assert_close(model(self.data),model(self.data),rtol=0,atol=0)
        zero=GraphSAGE_UniformScale(num_layers=1,dropout_p=0)
        self.assertEqual(zero.num_dropout_sites,0)
        torch.testing.assert_close(zero(self.data),zero(self.data),rtol=0,atol=0)

    def test_training_returns_one_real_scale_for_one_layer_and_final_eval(self):
        net=GraphSAGE_UniformScale(num_layers=1)
        modes=[]
        net.register_forward_pre_hook(lambda module,args:modes.append(module.training))
        A=csr_matrix((np.ones(self.edges.shape[1]),self.edges.numpy()),shape=(4,4))
        stats={}
        with patch.object(loop, 'GraphSAGE_UniformScale',return_value=net), patch.object(rtlog,'logger',logging.getLogger('test')):
            aligned,score,scales=loop.run_training(
                4,np.array([[0,0],[1,0],[1,1],[0,1]],dtype=np.float32),torch.tensor([0,1,2]),
                self.edges,self.data.x[:,-3:],A,'TEST',{'epochs':1},{},1,device='cpu',
                input_features='global_local',num_layers=1,architecture='uniform',
                run_stats=stats,return_all_scales=True)
        self.assertEqual(modes,[True,False])
        self.assertEqual(len(scales),1)
        self.assertEqual(stats['num_scale_branches'],1)
        self.assertEqual(stats['num_dropout_sites'],1)
        self.assertTrue(np.isfinite(aligned).all())
        self.assertTrue(np.isfinite(score))

    def test_invalid_inputs_are_rejected(self):
        for depth in (0,-1,True,1.5):
            with self.subTest(depth=depth),self.assertRaises(ValueError):
                GraphSAGE_UniformScale(num_layers=depth)
        for p in (float('nan'),-0.1,1,True):
            with self.subTest(p=p),self.assertRaises(ValueError):
                GraphSAGE_UniformScale(dropout_p=p)


if __name__=='__main__':
    unittest.main()
