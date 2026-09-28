"""Checks for positional inputs, fair controls, walk sampling and new training."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
import inspect
import unittest

import networkx as nx
import numpy as np
import torch
from torch import nn

from data import make_inputs
from models.improvements import (VARIANTS, POSITIONAL, WALK, landmark_positions, make_variant,
                          WalkSampler, fit_variant, StableScale)
from models import Ours


class ImprovementTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.network = nx.path_graph(64)
        cls.graph = make_inputs(torch.tensor(np.array(list(cls.network.edges())).T), 64)

    def test_anchor_rng_and_distances_match_graph_shortest_paths(self):
        positions, metadata = landmark_positions(self.graph, seed=7, landmarks=12)
        anchors = np.random.RandomState(7).choice(64, 12, replace=False)
        self.assertEqual(metadata["landmark_nodes"], anchors.tolist())
        distances = np.abs(np.arange(64)[:, None] - anchors)
        expected = np.log1p(distances)
        expected = (expected - expected.mean(0)) / (expected.std(0) + 1e-9)
        np.testing.assert_allclose(positions.numpy(), expected, atol=1e-6)
        repeat, repeated_meta = landmark_positions(self.graph, seed=7, landmarks=12)
        torch.testing.assert_close(positions, repeat, rtol=0, atol=0)
        self.assertEqual(metadata["position_sha256"], repeated_meta["position_sha256"])

    def test_unscaled_control_shares_initial_weights_and_training_rng(self):
        torch.manual_seed(13)
        scaled = make_variant("b_landmark", landmarks=12)
        rng = torch.get_rng_state().clone()
        torch.manual_seed(13)
        control = make_variant("control_landmark_sage", landmarks=12)
        torch.testing.assert_close(rng, torch.get_rng_state(), rtol=0, atol=0)
        for key, value in control.state_dict().items():
            torch.testing.assert_close(value, scaled.state_dict()[key], rtol=0, atol=0)

    def test_C_keeps_exact_legacy_encoder_initialization(self):
        torch.manual_seed(13)
        old = Ours()
        torch.manual_seed(13)
        actual = make_variant("c_walk")
        for key, value in old.state_dict().items():
            torch.testing.assert_close(value, actual.state_dict()[key], rtol=0, atol=0)

    def test_walk_positive_validity_negative_exclusion_and_reproducibility(self):
        positive, negative, lengths = WalkSampler(self.graph, 5).sample(500)
        repeat = WalkSampler(self.graph, 5).sample(500)
        torch.testing.assert_close(positive, repeat[0], rtol=0, atol=0)
        torch.testing.assert_close(negative, repeat[1], rtol=0, atol=0)
        self.assertEqual(positive.shape, (2, 500))
        self.assertEqual(negative.shape, (2, 500))
        distances = (positive[0] - positive[1]).abs().numpy()
        self.assertTrue(np.all((distances > 0) & (distances <= lengths)))
        self.assertTrue(np.all((lengths - distances) % 2 == 0))
        positives = {tuple(sorted(pair)) for pair in positive.T.tolist()}
        for u, v in negative.T.tolist():
            self.assertNotEqual(u, v)
            self.assertNotIn(tuple(sorted((u, v))), positives)
            self.assertFalse(self.network.has_edge(u, v))

    def test_all_trainable_parameters_receive_finite_gradients(self):
        positions, _ = landmark_positions(self.graph, 4, landmarks=12)
        for method in VARIANTS:
            with self.subTest(method=method):
                torch.manual_seed(4)
                model = make_variant(method, landmarks=12)
                z = model(self.graph) if method == "c_walk" else model(self.graph, positions)
                self.assertEqual(z.shape, (64, 8))
                self.assertTrue(torch.isfinite(z).all())
                z.square().mean().backward()
                for name, parameter in model.named_parameters():
                    self.assertIsNotNone(parameter.grad, name)
                    self.assertTrue(torch.isfinite(parameter.grad).all(), name)
        self.assertFalse(any(type(module).__name__ == 'SAGEConv' for module in
                             make_variant('control_landmark_mlp', landmarks=12).modules()))

    def test_bounded_positive_gates_and_small_training_budget(self):
        model = StableScale()
        for gate in model.gates:
            scale = torch.exp(0.5 * torch.tanh(gate(self.graph.structural)))
            torch.testing.assert_close(scale, torch.ones_like(scale))
        positions, _ = landmark_positions(self.graph, 1, 12)
        for method in ("a_stable", "b_landmark", "c_walk", "bc_landmark_walk"):
            embedding, meta, state = fit_variant(method, self.graph, 1, 8, 2, 0.002, 30, "cpu",
                                                  positions if method in POSITIONAL else None)
            self.assertTrue(np.isfinite(embedding).all())
            self.assertEqual(meta["positive_pair_budget"], 30)
            self.assertEqual(meta["positive_edges_per_epoch"] + meta["positive_walk_pairs_per_epoch"], 30)
            self.assertEqual(any(k.startswith("walk_head") for k in state), method in WALK)
            self.assertFalse(meta["encoder_uses_class_labels"])
        self.assertNotIn("labels", inspect.signature(fit_variant).parameters)
        self.assertNotIn("masks", inspect.signature(fit_variant).parameters)


if __name__ == "__main__":
    unittest.main()
