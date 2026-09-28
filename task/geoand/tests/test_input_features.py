"""Checks for constant-input degeneracy and the structural-input ablation."""
from pathlib import Path
import logging
import sys
import unittest
from unittest.mock import patch

import numpy as np
from scipy.sparse import csr_matrix
import torch
from torch_geometric.data import Data

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import geoand.cli as cli
import geoand.training.loop as loop
from geoand.training import data as tdata
from geoand.runtime import logging as rtlog
from geoand.models import GraphSAGE_SimpleScale


class InputFeatureTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(11)
        # An undirected path: every node has an incoming neighbor, degrees differ.
        self.edges = torch.tensor([[0, 1, 1, 2, 2, 3], [1, 0, 2, 1, 3, 2]])
        self.globals = torch.tensor([[1.0, 4.0]]).repeat(4, 1)
        self.density = torch.randn(4, 3)
        self.data = Data(x=torch.cat([self.globals, self.density], dim=1), edge_index=self.edges)

    def test_global_conv_is_constant_but_density_breaks_symmetry(self):
        net = GraphSAGE_SimpleScale().eval()
        first = net.conv1(self.globals, self.edges)
        torch.testing.assert_close(first, first[:1].expand_as(first))
        scaled = first * (1 + net.scale1(self.density))
        self.assertGreater(float(scaled.detach().std(dim=0).max()), 1e-4)

    def test_zero_in_degree_is_an_exception(self):
        net = GraphSAGE_SimpleScale().eval()
        edges = torch.tensor([[0, 1], [1, 0]])
        first = net.conv1(self.globals, edges)
        torch.testing.assert_close(first[0], first[1])
        torch.testing.assert_close(first[2], first[3])
        self.assertFalse(torch.allclose(first[0], first[2]))

    def test_local_mode_ignores_global_columns_and_uses_topology(self):
        net = GraphSAGE_SimpleScale('local').eval()
        changed_globals = self.data.clone()
        changed_globals.x[:, :2] *= 100
        torch.testing.assert_close(net(self.data), net(changed_globals), rtol=0, atol=0)
        # Same node features, different neighborhoods: the first layer now changes.
        other_edges = torch.tensor([[0, 2, 0, 3, 1, 3], [2, 0, 3, 0, 3, 1]])
        first = net.conv1(self.density, self.edges)
        other = net.conv1(self.density, other_edges)
        self.assertGreater(float((first - other).detach().abs().max()), 1e-4)

    def test_all_modes_support_gradients_and_deterministic_evaluation(self):
        for mode, channels in GraphSAGE_SimpleScale.INPUT_DIMS.items():
            with self.subTest(mode=mode):
                net = GraphSAGE_SimpleScale(mode)
                self.assertEqual(net.conv1.in_channels, channels)
                out, s1, s2 = net(self.data, return_scales=True)
                self.assertEqual(tuple(out.shape), (4, 2))
                self.assertEqual(tuple(s1.shape), (4, 128))
                self.assertEqual(tuple(s2.shape), (4, 128))
                out.square().sum().backward()
                for parameter in net.parameters():
                    self.assertIsNotNone(parameter.grad)
                    self.assertTrue(torch.isfinite(parameter.grad).all())
                net.eval()
                torch.testing.assert_close(net(self.data), net(self.data), rtol=0, atol=0)

    def test_training_scores_final_parameters_in_eval_mode(self):
        A = csr_matrix((np.ones(self.edges.shape[1]), self.edges.numpy()), shape=(4, 4))
        net = GraphSAGE_SimpleScale('local')
        training_modes = []
        initial_weight = net.output_mlp[-1].weight.detach().clone()
        net.register_forward_pre_hook(lambda module, args: training_modes.append(module.training))
        with patch.object(loop, 'GraphSAGE_SimpleScale', return_value=net), patch.object(rtlog, 'logger', logging.getLogger('test')):
            result = loop.run_training(
                4, np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=np.float32),
                torch.tensor([0, 1, 2]), self.edges, self.density, A, 'TEST',
                {'epochs': 1}, {}, 11, device='cpu', input_features='local')
        self.assertEqual(training_modes, [True, False])
        self.assertFalse(torch.equal(initial_weight, net.output_mlp[-1].weight))
        self.assertTrue(np.isfinite(result[0]).all())
        self.assertTrue(np.isfinite(result[1]))


if __name__ == '__main__':
    unittest.main()
