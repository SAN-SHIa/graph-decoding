"""Verify message-passing depth, density gates and controlled initialization."""
from pathlib import Path
import sys
import unittest

import torch
from torch_geometric.data import Data
from torch_geometric.nn import SAGEConv

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from geoand.models import GraphSAGE_SimpleScale


class DepthTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(11)
        edges = torch.tensor([[0, 1, 1, 2, 2, 3], [1, 0, 2, 1, 3, 2]])
        self.data = Data(x=torch.randn(4, 5), edge_index=edges)

    def test_effective_depth_gates_shapes_and_gradients(self):
        for mode in GraphSAGE_SimpleScale.INPUT_DIMS:
            for depth in range(1, 6):
                with self.subTest(mode=mode, depth=depth):
                    model = GraphSAGE_SimpleScale(mode, num_layers=depth)
                    calls = []
                    hooks = [module.register_forward_hook(lambda *args: calls.append(1))
                             for module in model.modules() if isinstance(module, SAGEConv)]
                    out, s1, s2 = model(self.data, return_scales=True)
                    self.assertEqual(len(calls), depth)
                    self.assertEqual(tuple(out.shape), (4, 2))
                    self.assertEqual(tuple(s1.shape), (4, 128))
                    self.assertEqual(tuple(s2.shape), (4, 128))
                    out.square().sum().backward()
                    for parameter in model.parameters():
                        self.assertIsNotNone(parameter.grad)
                        self.assertTrue(torch.isfinite(parameter.grad).all())
                    for hook in hooks:
                        hook.remove()

    def test_shared_initialization_and_dropout_rng_are_depth_independent(self):
        torch.manual_seed(7)
        baseline = GraphSAGE_SimpleScale('global_local')
        baseline_rng = torch.get_rng_state().clone()
        for depth in (1, 2, 4, 5):
            torch.manual_seed(7)
            variant = GraphSAGE_SimpleScale('global_local', depth)
            torch.testing.assert_close(torch.get_rng_state(), baseline_rng, rtol=0, atol=0)
            for name in ['conv1', 'scale1', 'scale2', 'output_mlp']:
                for key, value in getattr(baseline, name).state_dict().items():
                    torch.testing.assert_close(value, getattr(variant, name).state_dict()[key], rtol=0, atol=0)

    def test_pointwise_replacement_removes_only_neighbor_aggregation_initially(self):
        torch.manual_seed(7)
        baseline = GraphSAGE_SimpleScale('global_local')
        torch.manual_seed(7)
        shallow = GraphSAGE_SimpleScale('global_local', 1)
        features = torch.randn(4, 128)
        loops = torch.arange(4).repeat(2, 1)
        for name in ['conv2', 'conv3']:
            torch.testing.assert_close(getattr(shallow, name)(features), getattr(baseline, name)(features, loops), atol=1e-6, rtol=1e-5)

    def test_extra_scaling_preserves_shared_weights_rng_and_identity_gate_behavior(self):
        for depth in range(1, 6):
            with self.subTest(depth=depth):
                torch.manual_seed(19)
                legacy = GraphSAGE_SimpleScale('global_local', depth, scale_extra_layers=False).eval()
                rng = torch.get_rng_state().clone()
                torch.manual_seed(19)
                scaled = GraphSAGE_SimpleScale('global_local', depth, scale_extra_layers=True).eval()
                torch.testing.assert_close(torch.get_rng_state(), rng, rtol=0, atol=0)
                for name, value in legacy.state_dict().items():
                    torch.testing.assert_close(value, scaled.state_dict()[name], rtol=0, atol=0)
                self.assertEqual(len(scaled.extra_scales), max(0, depth - 3))
                self.assertEqual(sum(p.numel() for p in scaled.parameters()) -
                                 sum(p.numel() for p in legacy.parameters()), max(0, depth - 3) * 512)
                with torch.no_grad():
                    for gate in scaled.extra_scales:
                        gate.weight.zero_()
                        gate.bias.zero_()
                torch.testing.assert_close(scaled(self.data), legacy(self.data), rtol=0, atol=0)

    def test_each_extra_gate_changes_predictions_and_receives_nonzero_gradient(self):
        model = GraphSAGE_SimpleScale('global_local', 5).eval()
        self.assertIsNot(model.extra_scales[0].weight, model.extra_scales[1].weight)
        original = model(self.data).detach().clone()
        for gate in model.extra_scales:
            with torch.no_grad():
                gate.bias.add_(0.5)
            self.assertFalse(torch.equal(model(self.data), original))
            with torch.no_grad():
                gate.bias.sub_(0.5)
        model(self.data).square().sum().backward()
        for gate in model.extra_scales:
            self.assertGreater(float(gate.weight.grad.abs().sum()), 0)
            self.assertGreater(float(gate.bias.grad.abs().sum()), 0)

    def test_rejects_non_boolean_scaling_setting(self):
        for setting in ('false', 0, 1, None):
            with self.subTest(setting=setting), self.assertRaises(ValueError):
                GraphSAGE_SimpleScale(scale_extra_layers=setting)

    def test_rejects_invalid_depth(self):
        for depth in (0, -1, 1.5, True):
            with self.subTest(depth=depth), self.assertRaises(ValueError):
                GraphSAGE_SimpleScale(num_layers=depth)


if __name__ == '__main__':
    unittest.main()
