"""Run: .venv/bin/python -B downstream_task/pgnn_comparison/test_pgnn.py"""
import inspect
from pathlib import Path
import sys
import unittest
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import networkx as nx
import numpy as np
import torch

from data import make_inputs
from improvements import five_fields
from core import (Encoder, VARIANTS, anchor_distances, fit, official_model,
                  official_utils, sample_anchor_sets)


class PGNNTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.nxgraph = nx.watts_strogatz_graph(64, 4, .2, seed=3)
        cls.graph = make_inputs(torch.tensor(list(cls.nxgraph.edges())).T, 64)
        cls.anchors = sample_anchor_sets(64, 5)
        cls.weights, cls.closest = anchor_distances(cls.graph, cls.anchors)

    def test_official_anchor_rng_and_counts(self):
        np.random.seed(123)
        state = np.random.get_state()
        actual = sample_anchor_sets(64, 5)
        after = np.random.get_state()
        np.testing.assert_array_equal(state[1], after[1])
        self.assertEqual(state[2:], after[2:])
        np.random.seed(5)
        expected = official_utils.get_random_anchorset(64, c=1)
        self.assertEqual(len(actual), 36)
        for a, e in zip(actual, expected):
            np.testing.assert_array_equal(a, e)
        for n, k in ((2485, 121), (2120, 121), (19717, 196), (7487, 144)):
            self.assertEqual(len(sample_anchor_sets(n, 0)), k)

    def test_exact_distance_and_ties_against_official(self):
        for nxgraph in (nx.path_graph(9), nx.cycle_graph(16), self.nxgraph):
            graph = make_inputs(torch.tensor(list(nxgraph.edges())).T, len(nxgraph))
            dist = np.asarray(nx.floyd_warshall_numpy(nxgraph, nodelist=range(len(nxgraph))))
            anchors = sample_anchor_sets(len(nxgraph), 7)
            # Deliberately reverse source order to exercise first-index ties.
            anchors += [np.array([len(nxgraph) - 1, 0]), np.array([0, len(nxgraph) - 1])]
            expected = official_utils.get_dist_max(anchors, torch.tensor(1 / (dist + 1)), "cpu")
            actual = anchor_distances(graph, anchors)
            for a, e in zip(actual, expected):
                torch.testing.assert_close(a, e, rtol=0, atol=0)

    def test_native_is_official_forward_and_gradients(self):
        torch.manual_seed(10)
        wrapper = Encoder("pgnn_native_bc", 36).eval()
        torch.manual_seed(10)
        official = official_model.PGNN(5, 32, 32, 32, feature_pre=True, layer_num=2, dropout=True).eval()
        x = five_fields(self.graph, logarithmic=True)
        actual = wrapper(x, self.weights, self.closest)
        expected = official(SimpleNamespace(x=x, dists_max=self.weights, dists_argmax=self.closest))
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        actual.square().sum().backward()
        expected.square().sum().backward()
        for a, e in zip(wrapper.backbone.parameters(), official.parameters()):
            if a.grad is None or e.grad is None:
                self.assertIs(a.grad, e.grad)
            else:
                torch.testing.assert_close(a.grad, e.grad, rtol=0, atol=0)

    def test_adapter_shared_backbone_initialization(self):
        torch.manual_seed(10)
        native = Encoder("pgnn_native_bc", 36)
        rng = torch.get_rng_state()
        torch.manual_seed(10)
        adapter = Encoder("pgnn_8d_bc", 36)
        torch.testing.assert_close(rng, torch.get_rng_state(), rtol=0, atol=0)
        for k, v in native.backbone.state_dict().items():
            torch.testing.assert_close(v, adapter.backbone.state_dict()[k], rtol=0, atol=0)

    def test_shapes_budget_and_finite_training(self):
        for variant in VARIANTS:
            snapshots = {}
            fit(variant, self.graph, self.weights, self.closest, 3, [1, 2], .002, 30, "cpu",
                lambda e, z, m, s: snapshots.update({e: (z, m, s)}))
            z, meta, _ = snapshots[2]
            self.assertEqual(z.shape, (64, 8 if "8d" in variant else 36))
            self.assertTrue(np.isfinite(z).all())
            np.testing.assert_allclose(np.linalg.norm(z, axis=1), 1, atol=1e-6)
            self.assertEqual(meta["positive_pair_budget"], 30)
            self.assertEqual(meta["positive_edges_per_epoch"], 30 if variant.endswith("edge") else 15)
            self.assertEqual(meta["positive_walk_pairs_per_epoch"], 0 if variant.endswith("edge") else 15)
            self.assertFalse(meta["encoder_uses_class_labels"])
            self.assertEqual(snapshots[1][1]["history"], meta["history"][:1])

    def test_snapshot_rng_isolation(self):
        def run(checkpoints, perturb):
            result = {}
            def emit(e, z, m, s):
                result[e] = (z, m, s)
                if perturb:
                    torch.rand(11)
                    np.random.rand(13)
            fit("pgnn_8d_bc", self.graph, self.weights, self.closest, 4, checkpoints,
                .002, 30, "cpu", emit)
            return result[3]
        z1, m1, s1 = run([3], False)
        z2, m2, s2 = run([1, 3], True)
        np.testing.assert_array_equal(z1, z2)
        self.assertEqual(m1["history"], m2["history"])
        for k in s1:
            torch.testing.assert_close(s1[k], s2[k], rtol=0, atol=0)

    def test_no_label_interface(self):
        for func in (fit, Encoder.forward, anchor_distances):
            params = inspect.signature(func).parameters
            self.assertNotIn("labels", params)
            self.assertNotIn("masks", params)


if __name__ == "__main__":
    unittest.main()
