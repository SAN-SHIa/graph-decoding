import inspect
from pathlib import Path
import sys
import unittest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import networkx as nx
import numpy as np
import torch
from data import make_inputs
from improvements import landmark_positions, pair_loss
from bc_optimization import fit_trajectory, SkipLandmarkEncoder
from core import VARIANTS, make_encoder, fit


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.graph = make_inputs(torch.tensor(list(nx.cycle_graph(64).edges())).T, 64)
        cls.positions, _ = landmark_positions(cls.graph, 3, 12)

    def test_baseline_exact_training_replay(self):
        old, new = {}, {}
        fit_trajectory("bc_skip", self.graph, self.positions, 7, 8, [1, 3], .002, 50000, "cpu",
                       lambda e, z, m, s: old.update({e: (z, m, s)}))
        def emit(e, z, m, s):
            new[e] = (z, m, s)
            torch.rand(31)
            np.random.rand(27)
        fit("baseline", self.graph, self.positions, 7, [1, 3], "cpu", emit)
        for e in (1, 3):
            np.testing.assert_array_equal(old[e][0], new[e][0])
            self.assertEqual(old[e][1]["history"], new[e][1]["history"])
            for k in old[e][2]:
                torch.testing.assert_close(old[e][2][k], new[e][2][k], rtol=0, atol=0)

    def test_common_weights_and_rng(self):
        for variant in VARIANTS:
            torch.manual_seed(9)
            base = make_encoder("baseline", 12)
            rng = torch.get_rng_state()
            torch.manual_seed(9)
            model = make_encoder(variant, 12)
            torch.testing.assert_close(rng, torch.get_rng_state(), rtol=0, atol=0)
            for k, v in model.state_dict().items():
                if k.startswith("position_skip"):
                    continue
                bk = k.replace("layers.1.", "layers.2.") if variant == "shallow_clean" else k
                torch.testing.assert_close(v, base.state_dict()[bk], rtol=0, atol=0)

    def test_linear_skip_initial_equivalence(self):
        for left, right in (("baseline", "linear_skip"), ("no_gate", "clean")):
            torch.manual_seed(2)
            a = make_encoder(left, 12).eval()
            torch.manual_seed(2)
            b = make_encoder(right, 12).eval()
            torch.testing.assert_close(a(self.graph, self.positions), b(self.graph, self.positions), rtol=0, atol=0)

    def test_position_only_nonzero_pair_gradient(self):
        model = make_encoder("position_only", 12)
        z = model(self.graph, self.positions)
        loss = pair_loss(z, torch.tensor([[0, 1, 2], [1, 2, 3]]), torch.tensor([[0, 1, 2], [20, 25, 30]]))
        loss.backward()
        self.assertGreater(float(model.position_skip[-1].weight.grad.abs().sum()), 0)
        self.assertFalse(any(type(m).__name__ == "SAGEConv" for m in model.modules()))

    def test_all_variants_train_and_budgets(self):
        for variant in VARIANTS:
            snapshots = {}
            fit(variant, self.graph, self.positions, 5, [1, 2], "cpu",
                lambda e, z, m, s: snapshots.update({e: (z, m, s)}))
            z, meta, state = snapshots[2]
            self.assertEqual(z.shape, (64, 8))
            self.assertTrue(np.isfinite(z).all())
            self.assertTrue(all(torch.isfinite(t).all() for t in state.values()))
            self.assertEqual(meta["positive_pair_budget"], 64)
            self.assertEqual(meta["positive_edges_per_epoch"], 64 if variant == "edge_only" else 32)
            self.assertEqual("walk_head.weight" in state, variant != "edge_only")
            self.assertEqual(snapshots[1][1]["history"], meta["history"][:1])

    def test_all_reductions_and_topology(self):
        base = sum(p.numel() for p in make_encoder("baseline").parameters()) + 64
        self.assertEqual(base, 79728)
        for variant in VARIANTS:
            model = make_encoder(variant)
            n = sum(p.numel() for p in model.parameters()) + (0 if variant == "edge_only" else 64)
            self.assertLess(n, base)
        self.assertEqual(len(make_encoder("shallow_clean").layers), 2)
        self.assertEqual(len(make_encoder("clean").gates), 0)
        self.assertNotIn("labels", inspect.signature(fit).parameters)
        self.assertNotIn("masks", inspect.signature(fit).parameters)


if __name__ == "__main__":
    unittest.main()
