"""BCSkip branch ablations: module bookkeeping, init equivalence and toy dG runs."""
import csv
import logging
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch
import unittest
import numpy as np
import torch
from torch_geometric.data import Data
from torch_geometric.nn import SAGEConv
from scipy.sparse import csr_matrix

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'task'))
import geoand.cli as cli
import geoand.training.loop as loop
from geoand.training import data as tdata
from geoand.runtime import logging as rtlog
from geoand.models import BCSkip
from geoand.training.features import landmark_features


class BCSkipAblationTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.edge = torch.tensor([[0, 1, 2, 3, 4], [1, 2, 3, 4, 5]])
        self.A = csr_matrix((np.ones(5), self.edge.numpy()), shape=(6, 6))
        self.xy = np.array([[0., 0.], [1., .1], [2., .7], [3., -.2], [4., .8], [5., .3]], dtype=np.float32)
        self.density = torch.arange(18, dtype=torch.float32).reshape(6, 3) / 18
        self.positions, _ = landmark_features(self.edge, 6, 4, 9)
        self.base = torch.tensor([2., 6.]).repeat(6, 1)
        self.data = Data(x=torch.cat((self.base, self.density), 1),
                         edge_index=self.edge, positions=self.positions)

    def test_main_only_structure_and_params(self):
        model = BCSkip(ablation="main_only")
        self.assertEqual(sum(isinstance(m, SAGEConv) for m in model.modules()), 3)
        self.assertEqual(model.num_scale_branches, 2)
        self.assertEqual(model.num_dropout_sites, 2)
        self.assertFalse(hasattr(model, "position_skip"))
        # full BCSkip = 79268 params; the zero-initialized skip head carries 1122.
        self.assertEqual(sum(p.numel() for p in model.parameters()), 79268 - 1122)

    def test_skip_only_structure_and_params(self):
        model = BCSkip(4, ablation="skip_only")
        self.assertEqual(sum(isinstance(m, SAGEConv) for m in model.modules()), 0)
        self.assertEqual(model.num_scale_branches, 0)
        self.assertEqual(model.num_dropout_sites, 0)
        self.assertEqual(len(model.layers), 0)
        self.assertFalse(hasattr(model, "gates"))
        self.assertFalse(hasattr(model, "output_mlp"))
        expected = (model.landmarks * 32 + 32) + (32 * 32 + 32) + (32 * 2 + 2)
        self.assertEqual(sum(p.numel() for p in model.parameters()), expected)
        # Standard init (not the full model's zero head): an identically-zero
        # first-epoch output makes the Procrustes dG gradient degenerate.
        self.assertGreater(model.position_skip[-1].weight.count_nonzero(), 0)
        z, scales = model(self.data, return_scales=True)
        self.assertEqual(z.shape, (6, 2))
        self.assertEqual(scales, ())
        self.assertGreater(z.count_nonzero(), 0)

    def test_main_only_matches_full_model_at_init(self):
        # The skip head starts at zero, so eval outputs of the full model and
        # the main-only ablation coincide bit-for-bit under the same seed.
        torch.manual_seed(21)
        full = BCSkip(4).eval()
        torch.manual_seed(21)
        trunk = BCSkip(4, ablation="main_only").eval()
        with torch.no_grad():
            torch.testing.assert_close(full(self.data), trunk(self.data), rtol=0, atol=0)

    def test_ablation_forward_runs_and_grads(self):
        for ablation in ("main_only", "skip_only"):
            torch.manual_seed(3)
            model = BCSkip(4, ablation=ablation).train()
            z = model(self.data)
            z.square().sum().backward()
            self.assertTrue(all(p.grad is not None for p in model.parameters()))

    def test_unknown_ablation_rejected(self):
        with self.assertRaises(ValueError):
            BCSkip(ablation="both")

    def test_toy_dG_training_rows(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(rtlog, "logger", logging.getLogger("test")):
            for architecture in ("bc_skip_main", "bc_skip_bypass"):
                stats = {}
                path = Path(tmp) / f"{architecture}.csv"
                aligned, score, scales = loop.run_training(
                    6, self.xy, torch.arange(4), self.edge, self.density, self.A, "TOY",
                    {"epochs": 2}, {}, 5, device="cpu", architecture=architecture, landmarks=4,
                    history_path=path, run_stats=stats, return_all_scales=True)
                self.assertTrue(np.isfinite(aligned).all() and np.isfinite(score))
                self.assertEqual(stats["landmarks"], 4)
                self.assertEqual(stats["num_parameters"],
                                 62114 + 4 * 32 + 32 if architecture == "bc_skip_main" else 4 * 32 + 32 + 1122)
                self.assertEqual(stats["num_scale_branches"], 2 if architecture == "bc_skip_main" else 0)
                cache = torch.load(path.with_suffix(".pt"), weights_only=True)
                self.assertEqual(cache["architecture"], architecture)
                if architecture == "bc_skip_main":
                    with np.load(path.with_suffix(".npz")) as npz:
                        self.assertIn("structural_input", npz.files)
                        self.assertIn("edge_index", npz.files)
                else:
                    with np.load(path.with_suffix(".npz")) as npz:
                        self.assertNotIn("structural_input", npz.files)
                        self.assertNotIn("edge_index", npz.files)

    def test_cli_toy_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            expected = {"bc_skip_main": ("37", "3", "2", str(62114 + 4 * 32 + 32)),
                        "bc_skip_bypass": ("4", "0", "0", str(4 * 32 + 32 + 1122))}
            for name in ("bc_skip_main", "bc_skip_bypass"):
                out = Path(tmp) / name
                out.mkdir()
                with patch.object(sys, "argv", ["main.py", "--config", str(ROOT / f"configs/{name}.yaml"),
                                                "--landmarks", "4", "--epochs", "1", "--device", "cpu", "--no-viz"]), \
                     patch.object(cli, "make_run_dir", return_value=str(out)), \
                     patch.object(cli, "setup_logger", return_value=logging.getLogger("test")), \
                     patch.object(tdata, "prepare_data", return_value=(self.xy, torch.arange(4), np.zeros((6, 6)), 6)), \
                     patch.object(tdata, "prepare_knn_features", return_value=(self.A, self.edge, self.density)), \
                     patch.object(tdata, "prepare_eball_features", return_value=(self.A, self.edge, self.density)):
                    cli.main()
                with (out / "metrics.csv").open() as f:
                    rows = list(csv.DictReader(f))
                self.assertEqual(len(rows), 2)
                in_ch, nl, branches, params = expected[name]
                for row in rows:
                    self.assertEqual(row["architecture"], name)
                    self.assertEqual(row["in_channels"], in_ch)
                    self.assertEqual(row["num_layers"], nl)
                    self.assertEqual(row["num_scale_branches"], branches)
                    self.assertEqual(row["num_parameters"], params)
                    self.assertEqual(row["landmarks"], "4")


if __name__ == "__main__":
    unittest.main()
