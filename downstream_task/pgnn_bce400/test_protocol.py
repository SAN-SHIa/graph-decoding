from pathlib import Path
import sys
import importlib.util
import unittest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import networkx as nx
import numpy as np
import torch
from data import make_inputs
from core import fit, prepare_anchors, VARIANTS

spec = importlib.util.spec_from_file_location('old_pgnn', Path(__file__).resolve().parents[1] / 'pgnn_comparison/core.py')
old = importlib.util.module_from_spec(spec)
spec.loader.exec_module(old)


class Tests(unittest.TestCase):
    def test_native_replay_and_edge_only_adapter(self):
        torch.set_num_threads(1)
        graph = make_inputs(torch.tensor(list(nx.cycle_graph(32).edges())).T, 32)
        w, c, _ = prepare_anchors(graph, 0)
        previous = {}
        old.fit('pgnn_native_edge', graph, w, c, 0, [2], .004, 50000, 'cpu',
                lambda e, z, m, s: previous.update(z=z, m=m, s=s))
        for variant in VARIANTS:
            result = {}
            fit(variant, graph, w, c, 0, [2], .004, 50000, 'cpu',
                lambda e, z, m, s: result.update(z=z, m=m, s=s))
            self.assertEqual(result['z'].shape, (32, 8 if variant == 'pgnn_8d_edge' else 25))
            self.assertTrue(np.isfinite(result['z']).all())
            self.assertTrue(all(k.startswith('encoder.') for k in result['s']))
            self.assertEqual(result['m']['positive_walk_pairs_per_epoch'], 0)
            self.assertTrue(all(h['loss'] == h['edge_bce'] and 'walk_bce' not in h for h in result['m']['history']))
            if variant == 'pgnn_native_edge':
                np.testing.assert_array_equal(previous['z'], result['z'])
                self.assertEqual(previous['m']['history'], result['m']['history'])
                for k in previous['s']:
                    torch.testing.assert_close(previous['s'][k], result['s'][k], rtol=0, atol=0)


if __name__ == '__main__':
    unittest.main()
