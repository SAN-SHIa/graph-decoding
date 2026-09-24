import copy
import importlib.util
import inspect
from pathlib import Path
import sys
import unittest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import networkx as nx
import numpy as np
import torch
from data import make_inputs
from improvements import landmark_positions
from core import fit, make_encoder, VARIANTS, LEARNING_RATES
from report_results import choose

spec = importlib.util.spec_from_file_location('historical_core', Path(__file__).resolve().parents[1] / 'simplification/core.py')
historical = importlib.util.module_from_spec(spec)
spec.loader.exec_module(historical)


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.graph = make_inputs(torch.tensor(list(nx.cycle_graph(64).edges())).T, 64)
        cls.positions, _ = landmark_positions(cls.graph, 3, 12)

    def test_exact_old_edge_only_replay_and_callback_rng(self):
        old, new = {}, {}
        historical.fit('edge_only', self.graph, self.positions, 7, [1, 3], 'cpu',
                       lambda e, z, m, s: old.update({e: (z, m, s)}))
        def callback(e, z, m, s):
            new[e] = (z, m, s)
            torch.rand(31)
            np.random.rand(27)
        fit('edge_lr002', self.graph, self.positions, 7, [1, 3], 'cpu', callback)
        for e in (1, 3):
            np.testing.assert_array_equal(old[e][0], new[e][0])
            self.assertEqual(old[e][1]['history'], new[e][1]['history'])
            self.assertEqual(old[e][2].keys(), new[e][2].keys())
            for k in old[e][2]:
                torch.testing.assert_close(old[e][2][k], new[e][2][k], rtol=0, atol=0)

    def test_all_variants_only_edge_loss(self):
        for variant in VARIANTS:
            result = {}
            fit(variant, self.graph, self.positions, 5, [1, 2], 'cpu',
                lambda e, z, m, s: result.update({e: (z, m, s)}))
            z, details, state = result[2]
            self.assertEqual(z.shape, (64, 8))
            self.assertTrue(np.isfinite(z).all())
            self.assertEqual(details['positive_edges_per_epoch'], 64)
            self.assertEqual(details['positive_walk_pairs_per_epoch'], 0)
            self.assertEqual(details['lr'], LEARNING_RATES[variant])
            self.assertTrue(all(k.startswith('encoder.') for k in state))
            self.assertTrue(all(h['loss'] == h['edge_bce'] and 'walk_bce' not in h for h in details['history']))
            self.assertEqual(result[1][1]['history'], details['history'][:1])
            self.assertEqual(sum(p.numel() for p in make_encoder(variant).parameters()), 79664)
        self.assertNotIn('labels', inspect.signature(fit).parameters)
        self.assertNotIn('masks', inspect.signature(fit).parameters)

    def test_selection_never_reads_tests_and_tie_rule(self):
        config = dict(variants=list(VARIANTS), checkpoints=[200, 400], datasets=['a', 'b'])
        results = [dict(dataset=ds, method=f'{v}_e{e}',
                        probes=dict(tuned=dict(val=dict(accuracy=.6 if v == 'edge_lr004' else .5))))
                   for ds in config['datasets'] for v in VARIANTS for e in [200, 400] for _ in range(3)]
        selection = choose(results, config)
        self.assertEqual(selection['selected'], 'edge_lr004_e200')
        altered = copy.deepcopy(results)
        for r in altered:
            r['probes']['tuned']['test'] = {'accuracy': np.random.rand()}
        self.assertEqual(selection, choose(altered, config))


if __name__ == '__main__':
    unittest.main()
