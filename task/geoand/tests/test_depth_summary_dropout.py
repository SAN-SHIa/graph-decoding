"""Prevent dropout protocols from being pooled across seeds."""
from pathlib import Path
import sys
import tempfile
import unittest

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from summarize_depth_ablation import summarize


class DepthSummaryDropoutTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.depths = [1,2,3,4,5,6,8,10]
        for seed in (0,1):
            rows = []
            for graph in ('EBALL','KNN'):
                for depth in self.depths:
                    rows.append(dict(dataset='moon', seed=seed, n=8, graph=graph,
                                     input_features='global_local', num_layers=depth,
                                     num_parameters={1: 29346, 2: 45730}.get(depth, 53922+(depth-3)*33408), epochs=1, lr=0.002,
                                     train_nodes=6, test_nodes=2, train_seconds=1.0,
                                     dG_all=1.0/depth, dG_train=1.0/depth, dG_test=1.0/depth))
            directory = self.root / f'main-seed{seed}'
            directory.mkdir()
            pd.DataFrame(rows).to_csv(directory / 'metrics.csv', index=False)

    def test_historical_rows_receive_explicit_dropout_defaults(self):
        results, summary, deltas = summarize(self.root, self.depths)
        self.assertEqual(len(results), 32)
        self.assertTrue(results.dropout_p.eq(0.3).all())
        self.assertTrue(results.dropout_extra_layers.eq(False).all())
        self.assertTrue(summary.seed_count.eq(2).all())
        self.assertEqual(len(deltas), 14)

    def test_rejects_mixed_architectures_across_seeds(self):
        path = self.root / 'main-seed1/metrics.csv'
        frame = pd.read_csv(path)
        frame['architecture'] = 'uniform'
        frame.to_csv(path, index=False)
        with self.assertRaisesRegex(ValueError, 'consistent architecture'):
            summarize(self.root, self.depths)

    def test_rejects_mixed_dropout_placement_across_seeds(self):
        path = self.root / 'main-seed1/metrics.csv'
        frame = pd.read_csv(path)
        frame['dropout_extra_layers'] = True
        frame.to_csv(path, index=False)
        with self.assertRaisesRegex(ValueError, 'consistent dropout_extra_layers'):
            summarize(self.root, self.depths)

    def test_rejects_mixed_dropout_probability_across_seeds(self):
        path = self.root / 'main-seed1/metrics.csv'
        frame = pd.read_csv(path)
        frame['dropout_p'] = 0.2
        frame.to_csv(path, index=False)
        with self.assertRaisesRegex(ValueError, 'consistent dropout_p'):
            summarize(self.root, self.depths)


if __name__ == '__main__':
    unittest.main()
