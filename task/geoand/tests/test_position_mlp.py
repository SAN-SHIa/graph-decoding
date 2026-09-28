"""Synthetic-graph correctness tests only; no dataset comparison experiment."""
import logging
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import json
import csv
import numpy as np
import torch
from torch_geometric.data import Data
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import shortest_path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import geoand.cli as cli
import geoand.training.loop as loop
from geoand.training import data as tdata
from geoand.runtime import logging as rtlog
from geoand.models import PositionMLP
from geoand.evaluation.metrics import dG
from geoand.training.features import landmark_features


class PositionTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        # Directed storage, interpreted as an undirected chain for positions.
        self.edge = torch.tensor([[0, 1, 2, 3, 4], [1, 2, 3, 4, 5]])
        self.x = np.array([[0., 0.], [1., .1], [2., .7], [3., -.2], [4., .8], [5., .3]], dtype=np.float32)

    def test_exact_graph_hops_normalization_and_rng(self):
        np.random.seed(18)
        before = np.random.get_state()
        positions, meta = landmark_features(self.edge, 6, 4, 7)
        after = np.random.get_state()
        np.testing.assert_array_equal(before[1], after[1])
        self.assertEqual(before[2:], after[2:])
        selected = np.random.RandomState(7).choice(6, 4, replace=False)
        raw = np.abs(np.arange(6)[:, None] - selected[None, :])
        expected = np.log1p(raw)
        expected = ((expected - expected.mean(0)) / (expected.std(0) + 1e-9)).astype(np.float32)
        np.testing.assert_array_equal(positions.numpy(), expected)
        self.assertEqual(meta["landmark_nodes"], selected.tolist())
        self.assertFalse(meta["original_coordinates_used_for_features"])
        self.assertEqual(landmark_features(self.edge, 6, 500)[0].shape, (6, 6))

    def test_disconnected_graph_rejected_without_node_removal(self):
        with self.assertRaisesRegex(ValueError, "components"):
            landmark_features(torch.tensor([[0, 2], [1, 3]]), 4)
        for value in (0, -1, True, 1.5):
            with self.assertRaises(ValueError):
                landmark_features(self.edge, 6, value)

    def test_architecture_shapes_no_graph_gates_dropout(self):
        model = PositionMLP(500)
        linears = [m for m in model.modules() if isinstance(m, torch.nn.Linear)]
        self.assertEqual([(m.in_features, m.out_features) for m in linears], [(500, 32), (32, 32), (32, 2)])
        self.assertEqual(sum(p.numel() for p in model.parameters()), 17154)
        self.assertEqual(model.num_scale_branches, 0)
        self.assertEqual(model.num_dropout_sites, 0)
        data = Data(x=torch.randn(6, 500))
        z, scales = model(data, return_scales=True)
        self.assertEqual(z.shape, (6, 2))
        self.assertEqual(scales, ())
        model.eval()
        torch.testing.assert_close(z, model(data), rtol=0, atol=0)
        loss = dG(torch.from_numpy(self.x), model(data))
        loss.backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()))

    def test_dG_training_no_heldout_coordinate_supervision_and_saved_reload(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(rtlog, "logger", logging.getLogger("test")):
            saved = []
            for i in (0, 1):
                x = self.x.copy()
                if i:
                    x[4:] += 10  # Held-out coordinates must not alter training.
                stats = {}
                path = Path(tmp) / f"training_{i}.csv"
                result = loop.run_training(6, x, torch.arange(4), self.edge, None, None, "TOY",
                                           {"epochs": 2}, {}, 3, device="cpu", architecture="position_mlp",
                                           landmarks=4, history_path=path, run_stats=stats, return_all_scales=True)
                self.assertEqual(result[2], [])
                self.assertTrue(np.isfinite(result[0]).all())
                self.assertTrue(np.isfinite(result[1]))
                self.assertEqual(stats["landmarks"], 4)
                checkpoint = torch.load(path.with_suffix(".pt"), weights_only=True)
                saved.append(checkpoint["model_state_dict"])
                metadata = json.loads(path.with_suffix(".json").read_text())
                self.assertEqual(metadata["loss"], "dG")
                with np.load(path.with_suffix(".npz")) as values:
                    model = PositionMLP(checkpoint["landmarks"], checkpoint["output_dim"])
                    model.load_state_dict(saved[-1])
                    with torch.no_grad():
                        z = model(Data(x=torch.from_numpy(values["positions"]))).numpy()
                    np.testing.assert_array_equal(z, values["reconstruction"])
            for name in saved[0]:
                torch.testing.assert_close(saved[0][name], saved[1][name], rtol=0, atol=0)

    def test_cli_uses_new_model_without_launching_dataset_experiment(self):
        # Stop at the dataset preparation boundary. No real dataset is loaded.
        config = str(Path(__file__).resolve().parents[3] / "configs/position_mlp.yaml")
        with tempfile.TemporaryDirectory() as tmp:
            with patch.object(sys, "argv", ["main.py", "--config", config, "--no-viz"]), \
                 patch.object(cli, "make_run_dir", return_value=tmp), \
                 patch.object(cli, "setup_logger", return_value=logging.getLogger("test")), \
                 patch.object(tdata, "prepare_data", side_effect=RuntimeError("TEST_STOP")) as prepare:
                with self.assertRaisesRegex(RuntimeError, "TEST_STOP"):
                    cli.main()
                prepare.assert_called_once()

    def test_full_cli_on_mock_graph_and_effective_config_roundtrip(self):
        config = str(Path(__file__).resolve().parents[3] / "configs/position_mlp.yaml")
        adjacency = csr_matrix((np.ones(self.edge.shape[1]), self.edge.numpy()), shape=(6, 6))
        graph_result = (adjacency, self.edge, torch.zeros(6, 3))
        with tempfile.TemporaryDirectory() as tmp:
            for source in (config, str(Path(tmp) / "run_config.yaml")):
                with patch.object(sys, "argv", ["main.py", "--config", source, "--epochs", "1", "--device", "cpu", "--no-viz"]), \
                     patch.object(cli, "make_run_dir", return_value=tmp), \
                     patch.object(cli, "setup_logger", return_value=logging.getLogger("test")), \
                     patch.object(tdata, "prepare_data", return_value=(self.x, torch.arange(4), np.zeros((6, 6)), 6)), \
                     patch.object(tdata, "prepare_knn_features", return_value=graph_result), \
                     patch.object(tdata, "prepare_eball_features", return_value=graph_result):
                    cli.main()
                with (Path(tmp) / "metrics.csv").open() as handle:
                    rows = list(csv.DictReader(handle))
                self.assertEqual(len(rows), 2)
                for row in rows:
                    self.assertEqual(row["architecture"], "position_mlp")
                    self.assertEqual(row["input_features"], "landmark")
                    self.assertEqual(row["num_layers"], "0")
                    self.assertEqual(row["in_channels"], "6")
                    self.assertTrue(np.isfinite(float(row["dG_test"])))


if __name__ == "__main__":
    unittest.main()
