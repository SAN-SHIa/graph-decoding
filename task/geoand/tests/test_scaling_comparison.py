"""Check paired scaling statistics and rejection of mismatched protocols."""
from pathlib import Path
import sys
import tempfile
import unittest

import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from summarize_depth_ablation import compare_scaling_reference


class ScalingComparisonTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name) / 'new'
        self.old = Path(self.temp.name) / 'old'
        rows = []
        self.config = {'task': {'n': 8, 'train_ratio': 0.75},
                       'graph': {'K': 2, 'eball_scaling_factor': 2.7},
                       'training': {'epochs': 1, 'lr': 0.002}}
        for directory in (self.root, self.old):
            for seed in (0, 1):
                run = directory / f'main-seed{seed}'
                run.mkdir(parents=True)
                (run / 'run_config.yaml').write_text(yaml.safe_dump(self.config))
        for seed in (0, 1):
            for graph in ('EBALL', 'KNN'):
                for depth, count in ((3, 53922), (4, 86818), (5, 119714)):
                    rows.append(dict(dataset='moon', seed=seed, n=8, graph=graph,
                                     input_features='global_local', in_channels=5,
                                     num_layers=depth, num_parameters=count,
                                     epochs=1, lr=0.002, train_nodes=6, test_nodes=2,
                                     dG_all=1.0, dG_train=1.0, dG_test=1.0,
                                     run_dir=f'main-seed{seed}'))
        old = pd.DataFrame(rows)
        old.to_csv(self.old / 'all_metrics.csv', index=False)
        self.current = old.copy()
        self.current['scale_extra_layers'] = True
        extra = (self.current.num_layers - 3).clip(lower=0)
        self.current['num_parameters'] += extra * 512
        # Synthetic fixture: seed 0 improves by .1, seed 1 by .3 in extra layers.
        for metric in ('dG_all', 'dG_train', 'dG_test'):
            self.current[metric] -= (extra > 0) * (0.1 + self.current.seed * 0.2)

    def test_seed_pairing_delta_direction_and_unchanged_controls(self):
        pairs, summary = compare_scaling_reference(self.root, self.current, self.old)
        self.assertEqual(len(pairs), 12)
        self.assertTrue(pairs.loc[pairs.num_layers == 3, 'dG_test_delta'].eq(0).all())
        changed = summary[summary.num_layers > 3]
        self.assertTrue(changed.seed_count.eq(2).all())
        for mean in changed.dG_test_delta_mean:
            self.assertAlmostEqual(mean, -0.2)
        for sd in changed.dG_test_delta_std:
            self.assertAlmostEqual(sd, 0.2 ** 0.5 / (10 ** 0.5))
        self.assertTrue((self.root / 'scaling_comparison.md').exists())

    def test_rejects_changed_graph_settings_even_when_metrics_keys_match(self):
        self.config['graph']['K'] = 3
        (self.root / 'main-seed0/run_config.yaml').write_text(yaml.safe_dump(self.config))
        with self.assertRaisesRegex(ValueError, 'Mismatched graph'):
            compare_scaling_reference(self.root, self.current, self.old)

    def test_rejects_changed_dropout_in_scaling_only_comparison(self):
        for column, value in [('dropout_p', 0.2), ('dropout_extra_layers', True)]:
            changed = self.current.copy()
            changed[column] = value
            with self.subTest(column=column), self.assertRaisesRegex(ValueError, 'Missing matching legacy fit'):
                compare_scaling_reference(self.root, changed, self.old)

    def test_uniform_architecture_is_not_a_scaling_only_comparison(self):
        changed = self.current.copy()
        changed['architecture'] = 'uniform'
        with self.assertRaisesRegex(ValueError, 'legacy architecture only'):
            compare_scaling_reference(self.root, changed, self.old)

    def test_rejects_missing_matching_seed(self):
        self.current.loc[self.current.seed == 1, 'seed'] = 8
        with self.assertRaisesRegex(ValueError, 'Missing matching legacy fit'):
            compare_scaling_reference(self.root, self.current, self.old)


if __name__ == '__main__':
    unittest.main()
