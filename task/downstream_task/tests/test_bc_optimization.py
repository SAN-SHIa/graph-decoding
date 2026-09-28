"""Regression and protocol tests for the fixed BC optimization experiment."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
import inspect
import unittest

import networkx as nx
import numpy as np
import torch

from models.bc_optimization import (VARIANTS, RECONSTRUCT, SKIP, make_encoder,
                             variance_covariance, embedding_diagnostics, fit_trajectory)
from data import make_inputs
from models.improvements import landmark_positions, fit_variant, LandmarkEncoder


class BCOptimizationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        edges = torch.tensor(np.array(list(nx.cycle_graph(64).edges())).T)
        cls.graph = make_inputs(edges, 64)
        cls.positions, _ = landmark_positions(cls.graph, seed=3, landmarks=12)

    def test_original_BC_replay_with_random_callback_and_intermediate_snapshot(self):
        expected_z, expected_meta, expected_state = fit_variant(
            "bc_landmark_walk", self.graph, 9, 8, 3, 0.002, 30, "cpu", self.positions)
        snapshots = {}
        def emit(epoch, z, meta, state):
            snapshots[epoch] = (z.copy(), meta, state)
            # An evaluator must not perturb a continuing model's random stream.
            torch.rand(17)
            np.random.random(31)
        fit_trajectory("bc", self.graph, self.positions, 9, 8, [1, 3], 0.002, 30, "cpu", emit)
        z, meta, state = snapshots[3]
        np.testing.assert_array_equal(z, expected_z)
        self.assertEqual(state.keys(), expected_state.keys())
        for key in state:
            torch.testing.assert_close(state[key], expected_state[key], rtol=0, atol=0)
        for actual, expected in zip(meta["history"], expected_meta["history"]):
            for key in ("epoch", "loss", "edge_bce", "walk_bce"):
                self.assertEqual(actual[key], expected[key])
        self.assertEqual(len(snapshots[1][1]["history"]), 1)

    def test_skip_zero_init_preserves_backbone_output_and_rng(self):
        torch.manual_seed(4)
        base = make_encoder("bc", landmarks=12)
        rng = torch.get_rng_state().clone()
        torch.manual_seed(4)
        skip = make_encoder("bc_skip", landmarks=12)
        torch.testing.assert_close(rng, torch.get_rng_state(), rtol=0, atol=0)
        for key, tensor in base.state_dict().items():
            torch.testing.assert_close(tensor, skip.state_dict()[key], rtol=0, atol=0)
        torch.manual_seed(8)
        expected = base(self.graph, self.positions)
        torch.manual_seed(8)
        actual = skip(self.graph, self.positions)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        actual.square().mean().backward()
        self.assertGreater(skip.position_skip[-1].weight.grad.abs().sum(), 0)

    def test_unscaled_skip_control_keeps_common_initialization(self):
        torch.manual_seed(17)
        model = make_encoder("bc_skip_reconstruct", landmarks=12)
        rng = torch.get_rng_state().clone()
        torch.manual_seed(17)
        control = make_encoder("control_skip_reconstruct", landmarks=12)
        torch.testing.assert_close(rng, torch.get_rng_state(), rtol=0, atol=0)
        for key, tensor in control.state_dict().items():
            torch.testing.assert_close(tensor, model.state_dict()[key], rtol=0, atol=0)
        self.assertEqual(len(control.gates), 0)

    def test_vc_penalty_and_finite_gradient(self):
        torch.manual_seed(3)
        x = torch.randn(64, 8, dtype=torch.float64)
        q, _ = torch.linalg.qr(x - x.mean(0))
        white = q * np.sqrt(63)
        v, c = variance_covariance(white)
        self.assertLess(float(v + c), 1e-10)
        correlated = white[:, :1].repeat(1, 8).requires_grad_()
        v, c = variance_covariance(correlated)
        self.assertGreater(float(c.detach()), 1)
        (v + c).backward()
        self.assertTrue(torch.isfinite(correlated.grad).all())
        v, c = variance_covariance(torch.zeros(64, 8))
        self.assertAlmostEqual(float(v), 0.99, places=5)
        self.assertEqual(float(c), 0.0)

    def test_all_variants_train_finite_8D_and_follow_budget(self):
        for variant in VARIANTS:
            snapshots = {}
            with self.subTest(variant=variant):
                fit_trajectory(variant, self.graph, self.positions, 5, 8, [1, 2], 0.002, 30, "cpu",
                               lambda epoch, z, meta, state: snapshots.update({epoch: (z, meta, state)}))
                z, meta, state = snapshots[2]
                self.assertEqual(z.shape, (64, 8))
                self.assertTrue(np.isfinite(z).all())
                self.assertFalse(meta["encoder_uses_class_labels"])
                self.assertEqual(meta["positive_pair_budget"], 30)
                self.assertEqual(meta["positive_edges_per_epoch"], 15)
                self.assertEqual(meta["positive_walk_pairs_per_epoch"], 15)
                self.assertEqual(meta["position_skip"], variant in SKIP)
                self.assertEqual(any(k.startswith("reconstruction_head.") for k in state), variant in RECONSTRUCT)
                self.assertEqual(len(meta["history"]), 2)
                if variant in RECONSTRUCT:
                    self.assertEqual(meta["distance_reconstruction_nodes_per_epoch"], 64)
                    self.assertTrue(all("distance_reconstruction_mse" in row for row in meta["history"]))
                self.assertGreaterEqual(meta["embedding_diagnostics"]["effective_rank"], 1)
                self.assertLessEqual(meta["embedding_diagnostics"]["effective_rank"], 8.00001)

    def test_no_graph_convolution_in_MLP_and_no_label_interface(self):
        mlp = make_encoder("control_mlp_reconstruct", landmarks=12)
        self.assertFalse(any(type(module).__name__ == "SAGEConv" for module in mlp.modules()))
        self.assertEqual(len(mlp.gates), 0)
        self.assertNotIn("labels", inspect.signature(fit_trajectory).parameters)
        self.assertNotIn("masks", inspect.signature(fit_trajectory).parameters)
        with self.assertRaises(ValueError):
            make_encoder("not_approved")


if __name__ == "__main__":
    unittest.main()
