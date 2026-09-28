"""Verify dropout placement without running a dataset experiment."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch
import torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.nn import SAGEConv

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from geoand.models import GraphSAGE_SimpleScale


class DropoutTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(17)
        self.data = Data(x=torch.randn(8, 5), edge_index=torch.tensor(
            [[0,1,2,3,4,5,6,7,1,2,3,4,5,6,7,0], [1,2,3,4,5,6,7,0,0,1,2,3,4,5,6,7]]))

    def test_proposed_depths_apply_dropout_to_all_128d_blocks_and_support_gradients(self):
        for depth in (1,2,3,4,5,6,8,10):
            with self.subTest(depth=depth):
                model = GraphSAGE_SimpleScale('global_local', depth, dropout_extra_layers=True)
                self.assertEqual(sum(isinstance(m, SAGEConv) for m in model.modules()), depth)
                self.assertEqual(model.num_dropout_sites, max(2, depth - 1))
                with patch('geoand.models.simple_scale.F.dropout', wraps=F.dropout) as dropout:
                    prediction = model(self.data)
                self.assertEqual(dropout.call_count, max(2, depth - 1))
                for call in dropout.call_args_list:
                    self.assertEqual(tuple(call.args[0].shape), (8, 128))
                    self.assertEqual(call.kwargs, dict(p=0.3, training=True))
                self.assertEqual(tuple(prediction.shape), (8, 2))
                prediction.square().sum().backward()
                for name, parameter in model.named_parameters():
                    self.assertIsNotNone(parameter.grad, name)
                    self.assertTrue(torch.isfinite(parameter.grad).all(), name)

    def test_enabling_extra_dropout_preserves_weights_initial_rng_and_eval_results(self):
        for depth in (1,2,3,4,5,6,8,10):
            with self.subTest(depth=depth):
                torch.manual_seed(42)
                legacy = GraphSAGE_SimpleScale('global_local', depth)
                rng = torch.get_rng_state().clone()
                torch.manual_seed(42)
                proposed = GraphSAGE_SimpleScale('global_local', depth, dropout_extra_layers=True)
                torch.testing.assert_close(torch.get_rng_state(), rng, rtol=0, atol=0)
                self.assertEqual(legacy.state_dict().keys(), proposed.state_dict().keys())
                for name, value in legacy.state_dict().items():
                    torch.testing.assert_close(proposed.state_dict()[name], value, rtol=0, atol=0)
                legacy.eval(); proposed.eval()
                torch.testing.assert_close(legacy(self.data), proposed(self.data), rtol=0, atol=0)
                torch.testing.assert_close(proposed(self.data), proposed(self.data), rtol=0, atol=0)

    def test_extra_dropout_changes_training_predictions_only_where_extra_blocks_exist(self):
        for depth in (1,2,3,4,5):
            torch.manual_seed(5)
            legacy = GraphSAGE_SimpleScale('global_local', depth)
            torch.manual_seed(5)
            proposed = GraphSAGE_SimpleScale('global_local', depth, dropout_extra_layers=True)
            torch.manual_seed(33)
            old_prediction = legacy(self.data)
            torch.manual_seed(33)
            new_prediction = proposed(self.data)
            if depth <= 3:
                torch.testing.assert_close(old_prediction, new_prediction, rtol=0, atol=0)
            else:
                self.assertFalse(torch.equal(old_prediction, new_prediction))

    def test_zero_probability_disables_all_dropout(self):
        model = GraphSAGE_SimpleScale('global_local', 5, dropout_p=0, dropout_extra_layers=True)
        self.assertEqual(model.num_dropout_sites, 0)
        train_prediction = model(self.data)
        torch.testing.assert_close(train_prediction, model(self.data), rtol=0, atol=0)
        model.eval()
        torch.testing.assert_close(train_prediction, model(self.data), rtol=0, atol=0)

    def test_invalid_dropout_settings_fail_early(self):
        for p in (-0.1, 1, 2, float('nan'), float('inf'), '0.3', True, None):
            with self.subTest(p=p), self.assertRaises(ValueError):
                GraphSAGE_SimpleScale(dropout_p=p)
        for setting in ('false', 0, 1, None):
            with self.subTest(setting=setting), self.assertRaises(ValueError):
                GraphSAGE_SimpleScale(dropout_extra_layers=setting)


if __name__ == '__main__':
    unittest.main()
