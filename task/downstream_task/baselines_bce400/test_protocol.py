"""Ensure the comparison adapter leaves historical baseline training unchanged."""
from pathlib import Path
import sys
import unittest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import networkx as nx
import numpy as np
import torch
from data import make_inputs
from training import fit_encoder
from core import VARIANTS, fit


class Tests(unittest.TestCase):
    def test_exact_historical_training_and_no_position_input(self):
        torch.set_num_threads(1)
        graph = make_inputs(torch.tensor(list(nx.cycle_graph(32).edges())).T, 32)
        for method in VARIANTS:
            with self.subTest(method=method):
                z, details, state = fit_encoder(method, graph, 0, 8, 2, .004, 50000, 'cpu')
                result = []
                # None proves the adapter cannot use the landmark feature tensor.
                fit(method, graph, None, 0, [2], 'cpu', lambda *args: result.append(args))
                epoch, new_z, new_details, new_state = result[0]
                self.assertEqual(epoch, 2)
                np.testing.assert_array_equal(z, new_z)
                for key in state:
                    torch.testing.assert_close(state[key], new_state[key], rtol=0, atol=0)
                self.assertEqual(new_details['lr'], .004)
                self.assertEqual(new_details['positive_walk_pairs_per_epoch'], 0)
                self.assertFalse(new_details['landmark_features_used'])
                self.assertFalse(new_details['encoder_uses_class_labels'])
                self.assertEqual([h['loss'] for h in details['history']],
                                 [h['edge_bce'] for h in new_details['history']])


if __name__ == '__main__':
    unittest.main()
