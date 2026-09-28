"""Encoder equivalence and toy-only dG integration tests; no dataset runs."""
import ast
import csv
import json
import logging
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from torch_geometric.nn import SAGEConv
from torch_geometric.data import Data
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


def original_encoder_class():
    # Read the actual frozen definitions without importing downstream runners
    # or colliding with their top-level 'models'/'training' module names.
    namespace = {"torch": torch, "nn": nn, "F": F, "SAGEConv": SAGEConv}
    for file, names in (("models/encoders.py", {"tiny_sage_weights"}),
                        ("models/improvements.py", {"five_fields", "LandmarkEncoder"}),
                        ("models/bc_optimization.py", {"SkipLandmarkEncoder"})):
        path = ROOT / "task" / "downstream_task" / file
        tree = ast.parse(path.read_text())
        tree.body = [node for node in tree.body if getattr(node, "name", None) in names]
        exec(compile(tree, str(path), "exec"), namespace)
    return namespace["SkipLandmarkEncoder"]


class BCSkipGeometryTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.edge = torch.tensor([[0, 1, 2, 3, 4], [1, 2, 3, 4, 5]])
        self.A = csr_matrix((np.ones(5), self.edge.numpy()), shape=(6, 6))
        self.xy = np.array([[0., 0.], [1., .1], [2., .7], [3., -.2], [4., .8], [5., .3]], dtype=np.float32)
        self.density = torch.arange(18, dtype=torch.float32).reshape(6, 3) / 18

    def test_exact_downstream_weights_rng_forward_and_gradients(self):
        reference_class = original_encoder_class()
        positions, _ = landmark_features(self.edge, 6, 4, 9)
        base = torch.tensor([2., 6.]).repeat(6, 1)
        graph = SimpleNamespace(base=base, structural=self.density, edge_index=self.edge)
        data = Data(x=torch.cat((base, self.density), 1), edge_index=self.edge, positions=positions)
        for dim in (2, 8):
            torch.manual_seed(7)
            reference = reference_class(4, dim)
            expected_rng = torch.get_rng_state()
            torch.manual_seed(7)
            model = BCSkip(4, dim)
            torch.testing.assert_close(torch.get_rng_state(), expected_rng, rtol=0, atol=0)
            for key, value in reference.state_dict().items():
                torch.testing.assert_close(value, model.state_dict()[key], rtol=0, atol=0)
            for train in (False, True):
                reference.train(train)
                model.train(train)
                torch.manual_seed(13)
                expected = reference(graph, positions)
                torch.manual_seed(13)
                actual = model(data)
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            expected.square().sum().backward()
            actual.square().sum().backward()
            for (key, p), (_, q) in zip(reference.named_parameters(), model.named_parameters()):
                torch.testing.assert_close(p.grad, q.grad, rtol=0, atol=0, msg=key)

    def test_structure_and_zero_skip(self):
        model = BCSkip()
        self.assertEqual(sum(isinstance(m, SAGEConv) for m in model.modules()), 3)
        self.assertEqual(model.num_scale_branches, 2)
        self.assertEqual(model.num_dropout_sites, 2)
        self.assertEqual(sum(p.numel() for p in model.parameters()), 79268)
        self.assertEqual(model.position_skip[-1].weight.count_nonzero(), 0)
        self.assertEqual(model.position_skip[-1].bias.count_nonzero(), 0)
        with self.assertRaises(ValueError):
            BCSkip(0)

    def test_dG_training_reload_and_heldout_targets(self):
        states = []
        with tempfile.TemporaryDirectory() as tmp, patch.object(rtlog, "logger", logging.getLogger("test")):
            for i in (0, 1):
                targets = self.xy.copy()
                if i:
                    targets[4:] += 20
                path = Path(tmp) / f"toy{i}.csv"
                stats = {}
                aligned, score, scales = loop.run_training(
                    6, targets, torch.arange(4), self.edge, self.density, self.A, "TOY",
                    {"epochs": 2}, {}, 5, device="cpu", architecture="bc_skip", landmarks=4,
                    history_path=path, run_stats=stats, return_all_scales=True)
                self.assertTrue(np.isfinite(aligned).all() and np.isfinite(score))
                self.assertEqual([s.shape for s in scales], [(6, 128), (6, 128)])
                self.assertEqual(stats["num_scale_branches"], 2)
                checkpoint = torch.load(path.with_suffix(".pt"), weights_only=True)
                self.assertEqual(checkpoint["architecture"], "bc_skip")
                states.append(checkpoint["model_state_dict"])
                self.assertFalse(any("walk" in k for k in states[-1]))
                self.assertEqual(json.loads(path.with_suffix(".json").read_text())["loss"], "dG")
                with np.load(path.with_suffix(".npz")) as cache:
                    model = BCSkip(4).eval()
                    model.load_state_dict(states[-1])
                    data = Data(x=torch.from_numpy(cache["structural_input"]),
                                positions=torch.from_numpy(cache["positions"]),
                                edge_index=torch.from_numpy(cache["edge_index"]))
                    with torch.no_grad():
                        np.testing.assert_array_equal(model(data).numpy(), cache["reconstruction"])
            for key in states[0]:
                torch.testing.assert_close(states[0][key], states[1][key], rtol=0, atol=0)

    def test_cli_toy_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            for config in (str(ROOT / "configs/bc_skip.yaml"), str(Path(tmp) / "run_config.yaml")):
                with patch.object(sys, "argv", ["main.py", "--config", config, "--epochs", "1", "--device", "cpu", "--no-viz"]), \
                     patch.object(cli, "make_run_dir", return_value=tmp), \
                     patch.object(cli, "setup_logger", return_value=logging.getLogger("test")), \
                     patch.object(tdata, "prepare_data", return_value=(self.xy, torch.arange(4), np.zeros((6, 6)), 6)), \
                     patch.object(tdata, "prepare_knn_features", return_value=(self.A, self.edge, self.density)), \
                     patch.object(tdata, "prepare_eball_features", return_value=(self.A, self.edge, self.density)):
                    cli.main()
                with (Path(tmp) / "metrics.csv").open() as f:
                    rows = list(csv.DictReader(f))
                self.assertEqual(len(rows), 2)
                for row in rows:
                    self.assertEqual(row["architecture"], "bc_skip")
                    self.assertEqual(row["in_channels"], "37")
                    self.assertEqual(row["num_layers"], "3")
                    self.assertEqual(row["num_scale_branches"], "2")
                    self.assertEqual(row["num_dropout_sites"], "2")


if __name__ == "__main__":
    unittest.main()
