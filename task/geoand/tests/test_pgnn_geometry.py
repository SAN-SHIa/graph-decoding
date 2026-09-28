"""Official-backbone equivalence and toy-only dG integration tests; no dataset runs."""
import csv
import importlib.util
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
from torch_geometric.data import Data
from scipy.sparse import csr_matrix
import networkx as nx

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'task'))
import geoand.cli as cli
import geoand.training.loop as loop
from geoand.training import data as tdata
from geoand.runtime import logging as rtlog
from geoand.models.pgnn import anchor_features, official_anchor_sets, PGNNEncoder, COMMIT


def official_module(name):
    path = ROOT / "task" / "downstream_task" / "pgnn_reference" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"pgnn_official_{name}_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class PGNNGeometryTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.edge = torch.tensor([[0, 1, 2, 3, 4], [1, 2, 3, 4, 5]])
        self.A = csr_matrix((np.ones(5), self.edge.numpy()), shape=(6, 6))
        self.xy = np.array([[0., 0.], [1., .1], [2., .7], [3., -.2], [4., .8], [5., .3]], dtype=np.float32)
        self.density = torch.arange(18, dtype=torch.float32).reshape(6, 3) / 18

    def test_anchor_sampling_matches_official(self):
        official = official_module("utils")
        state = np.random.get_state()
        try:
            np.random.seed(3)
            expected = official.get_random_anchorset(6, c=1)
        finally:
            np.random.set_state(state)
        actual = official_anchor_sets(6, 3)
        self.assertEqual(len(actual), len(expected))
        for sampled, reference in zip(actual, expected):
            np.testing.assert_array_equal(sampled, reference)

    def test_anchor_features_match_official_dist_max(self):
        # Star graph: every pair of leaves is equidistant (2 hops), so ties are common.
        star_edge = torch.tensor([[0] * 5, [1, 2, 3, 4, 5]])
        official_utils = official_module("utils")
        graph = nx.Graph()
        graph.add_edges_from(star_edge.t().tolist())
        hops = np.zeros((6, 6))
        for source, lengths in nx.all_pairs_shortest_path_length(graph):
            for target, length in lengths.items():
                hops[source, target] = length
        dist = torch.tensor(1.0 / (hops + 1))
        for seed in range(4):
            weights, closest, metadata = anchor_features(star_edge, 6, seed)
            state = np.random.get_state()
            try:
                np.random.seed(seed)
                anchorset = official_utils.get_random_anchorset(6, c=1)
            finally:
                np.random.set_state(state)
            dist_max, dist_argmax = official_utils.get_dist_max(anchorset, dist, "cpu")
            torch.testing.assert_close(weights, dist_max, rtol=0, atol=0)
            torch.testing.assert_close(closest.long(), dist_argmax, rtol=0, atol=0)
            self.assertEqual(metadata["anchor_count"], weights.shape[1])
            self.assertEqual(metadata["official_commit"], COMMIT)
            self.assertEqual(metadata["disconnected_policy"], "error")

    def test_disconnected_graph_rejected(self):
        with self.assertRaises(ValueError):
            anchor_features(torch.tensor([[0], [1]]), 6, 0)

    def test_backbone_matches_official(self):
        official_model = official_module("model")
        for input_dim in (5, 1):
            with self.subTest(input_dim=input_dim):
                torch.manual_seed(7)
                reference = official_model.PGNN(input_dim=input_dim, feature_dim=32, hidden_dim=32, output_dim=32,
                                                feature_pre=True, layer_num=2, dropout=True)
                state_after_reference = torch.get_rng_state()
                torch.manual_seed(7)
                encoder = PGNNEncoder(4, input_dim=input_dim)
                # The forked head init must not perturb the backbone's RNG stream.
                torch.testing.assert_close(torch.get_rng_state(), state_after_reference, rtol=0, atol=0)
                for key, value in reference.state_dict().items():
                    torch.testing.assert_close(value, encoder.backbone.state_dict()[key], rtol=0, atol=0, msg=key)
                message = SimpleNamespace(x=torch.randn(6, input_dim), dists_max=torch.rand(6, 4),
                                          dists_argmax=torch.randint(6, (6, 4)))
                for training in (False, True):
                    reference.train(training)
                    encoder.train(training)
                    torch.manual_seed(13)
                    expected = reference(message)
                    torch.manual_seed(13)
                    actual = encoder.backbone(message)
                    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                    self.assertEqual(encoder(message).shape, (6, 2))
                expected.square().sum().backward()
                actual.square().sum().backward()
                for (key, p), (_, q) in zip(reference.named_parameters(), encoder.backbone.named_parameters()):
                    torch.testing.assert_close(p.grad, q.grad, rtol=0, atol=0, msg=key)

    def test_encoder_structure(self):
        model = PGNNEncoder(4)
        self.assertEqual(model.num_scale_branches, 0)
        self.assertEqual(model.num_dropout_sites, 1)
        self.assertEqual(model.head.weight.shape, (2, 4))
        self.assertEqual(model.backbone.linear_pre.in_features, 5)
        self.assertEqual(PGNNEncoder(4, input_dim=1).backbone.linear_pre.in_features, 1)
        with self.assertRaises(ValueError):
            PGNNEncoder(0)
        with self.assertRaises(ValueError):
            PGNNEncoder(4, input_dim=0)
        bad = SimpleNamespace(x=torch.randn(6, 5), dists_max=torch.rand(6, 3),
                              dists_argmax=torch.randint(6, (6, 3)))
        with self.assertRaises(ValueError):
            model(bad)

    def test_dG_training_reload(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(rtlog, "logger", logging.getLogger("test")):
            path = Path(tmp) / "toy.csv"
            stats = {}
            aligned, score, scales = loop.run_training(
                6, self.xy, torch.arange(4), self.edge, self.density, self.A, "TOY",
                {"epochs": 2}, {}, 5, device="cpu", architecture="pgnn",
                history_path=path, run_stats=stats, return_all_scales=True)
            self.assertTrue(np.isfinite(aligned).all() and np.isfinite(score))
            self.assertEqual(scales, ())
            self.assertEqual(stats["anchor_sets"], 4)
            self.assertEqual(stats["num_scale_branches"], 0)
            checkpoint = torch.load(path.with_suffix(".pt"), weights_only=True)
            self.assertEqual(checkpoint["architecture"], "pgnn")
            self.assertEqual(json.loads(path.with_suffix(".json").read_text())["loss"], "dG")
            with np.load(path.with_suffix(".npz")) as cache:
                model = PGNNEncoder(4).eval()
                model.load_state_dict(checkpoint["model_state_dict"])
                data = Data(x=torch.from_numpy(cache["input_fields"]),
                            dists_max=torch.from_numpy(cache["dists_max"]),
                            dists_argmax=torch.from_numpy(cache["dists_argmax"]))
                with torch.no_grad():
                    np.testing.assert_array_equal(model(data).numpy(), cache["reconstruction"])

    def test_dG_training_ones(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(rtlog, "logger", logging.getLogger("test")):
            path = Path(tmp) / "toy.csv"
            stats = {}
            aligned, score, _ = loop.run_training(
                6, self.xy, torch.arange(4), self.edge, self.density, self.A, "TOY",
                {"epochs": 2}, {}, 5, device="cpu", architecture="pgnn", pgnn_input="ones",
                history_path=path, run_stats=stats, return_all_scales=True)
            self.assertTrue(np.isfinite(aligned).all() and np.isfinite(score))
            self.assertEqual(stats["anchor_sets"], 4)
            record = json.loads(path.with_suffix(".json").read_text())
            self.assertEqual(record["pgnn_input"], "ones")
            self.assertIn("all-ones", record["input_fields"])
            checkpoint = torch.load(path.with_suffix(".pt"), weights_only=True)
            self.assertEqual(checkpoint["pgnn_input"], "ones")
            with np.load(path.with_suffix(".npz")) as cache:
                self.assertEqual(cache["input_fields"].shape, (6, 1))
                self.assertEqual(cache["input_fields"].sum(), 6.0)
                model = PGNNEncoder(4, input_dim=1).eval()
                model.load_state_dict(checkpoint["model_state_dict"])
                data = Data(x=torch.from_numpy(cache["input_fields"]),
                            dists_max=torch.from_numpy(cache["dists_max"]),
                            dists_argmax=torch.from_numpy(cache["dists_argmax"]))
                with torch.no_grad():
                    np.testing.assert_array_equal(model(data).numpy(), cache["reconstruction"])

    def test_cli_toy_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            for config, in_channels in ((ROOT / "configs/pgnn.yaml", "5"), (ROOT / "configs/pgnn_ones.yaml", "1")):
                with patch.object(sys, "argv", ["main.py", "--config", str(config), "--epochs", "1", "--device", "cpu", "--no-viz"]), \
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
                    self.assertEqual(row["architecture"], "pgnn")
                    self.assertEqual(row["in_channels"], in_channels)
                    self.assertEqual(row["num_layers"], "2")
                    self.assertEqual(row["num_scale_branches"], "0")
                    self.assertEqual(row["num_dropout_sites"], "1")
                    self.assertEqual(row["dropout_p"], "0.5")
                    self.assertEqual(row["anchor_sets"], "4")
                expected_features = "global_local" if in_channels == "5" else "ones"
                self.assertEqual({row["input_features"] for row in rows}, {expected_features})

    def test_cli_rejects_misuse(self):
        with tempfile.TemporaryDirectory() as tmp:
            for argv in (["main.py", "--config", str(ROOT / "configs/bc_skip.yaml"), "--pgnn-input", "ones"],
                         ["main.py", "--config", str(ROOT / "configs/pgnn.yaml"), "--pgnn-input", "bad"],
                         ["main.py", "--config", str(ROOT / "configs/pgnn.yaml"), "--pgnn-input", "ones", "--num-layers", "3"]):
                with self.subTest(argv=argv), \
                     patch.object(sys, "argv", argv), \
                     patch.object(cli, "make_run_dir", return_value=tmp) as run_dir, \
                     patch.object(cli, "setup_logger", return_value=logging.getLogger("test")):
                    with self.assertRaises(SystemExit):
                        cli.main()
                    run_dir.assert_not_called()


if __name__ == "__main__":
    unittest.main()
