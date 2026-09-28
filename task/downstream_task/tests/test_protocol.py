"""Meaningful checks for faithful reconstruction and leakage-sensitive protocol."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
_sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))  # repo/task for geoand
import importlib.util
from pathlib import Path
import sys
import unittest

sys.dont_write_bytecode = True

import networkx as nx
import numpy as np
import scipy.sparse as sp
import torch
from torch_geometric.data import Data

from data import GraphInputs, ROOT, make_inputs, validate_splits
from models.icml2023 import reconstruct
from models import Ours, OursUniform3, make_model
from training import EdgeSampler, linear_probes


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class ProtocolTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        graph = nx.barabasi_albert_graph(64, 3, seed=9)
        edges = np.array(list(graph.edges())).T
        cls.graph = make_inputs(torch.tensor(edges), 64)

    def test_original_ours_port_is_exact_at_dim_two(self):
        import geoand.models as _gm
        class _Source: GraphSAGE_SimpleScale = _gm.GraphSAGE_SimpleScale
        source = _Source
        torch.manual_seed(4)
        original = source.GraphSAGE_SimpleScale().eval()
        torch.manual_seed(4)
        port = Ours(dim=2).eval()
        for key, value in original.state_dict().items():
            torch.testing.assert_close(value, port.state_dict()[key], rtol=0, atol=0)
        data = Data(x=torch.cat((self.graph.base, self.graph.structural), 1),
                    edge_index=self.graph.edge_index)
        torch.testing.assert_close(original(data), port(self.graph), rtol=0, atol=0)

    def test_uniform_three_layer_port_is_exact_at_dim_two(self):
        import geoand.models as _gm
        class _Source: GraphSAGE_UniformScale = _gm.GraphSAGE_UniformScale
        source = _Source
        torch.manual_seed(4)
        original = source.GraphSAGE_UniformScale(
            input_features="global_local", num_layers=3, dropout_p=0.3).eval()
        torch.manual_seed(4)
        port = OursUniform3(dim=2, dropout_p=0.3).eval()
        self.assertEqual(set(original.state_dict()), set(port.state_dict()))
        for key, value in original.state_dict().items():
            torch.testing.assert_close(value, port.state_dict()[key], rtol=0, atol=0)
        data = Data(x=torch.cat((self.graph.base, self.graph.structural), 1),
                    edge_index=self.graph.edge_index)
        torch.testing.assert_close(original(data), port(self.graph), rtol=0, atol=0)

    def test_reference_reconstruction_geometry(self):
        path = ROOT / "reference" / "util.py"
        self.assertTrue(path.exists(), "Download pinned author code with prepare_data.py --reference")
        source = load_module(path, "author_reference")
        edges = self.graph.edge_index.numpy()
        n, m, dim = self.graph.num_nodes, 24, 8
        degree = 2 * self.graph.degree.numpy()
        fr = np.concatenate((edges[0], edges[1]))
        to = np.concatenate((edges[1], edges[0]))
        transition = sp.csr_matrix((1.0 / degree[fr], (fr, to)), shape=(n, n))
        stationary = source.stationary(transition)
        np.testing.assert_allclose(stationary, n*degree/degree.sum(), rtol=1e-5, atol=1e-6)
        np.random.seed(13)
        reference = source.reconstruct_full(dim, degree, n*degree/degree.sum(), n, m, fr, to)
        actual, _ = reconstruct(self.graph, seed=13, dim=dim, landmarks=m)
        # Eigenvector signs are arbitrary; Gram matrices compare the geometry.
        np.testing.assert_allclose(actual @ actual.T, reference @ reference.T, rtol=1e-5, atol=1e-5)

    def test_negative_edges_are_absent(self):
        sampler = EdgeSampler(self.graph.edge_index, self.graph.num_nodes, 11)
        pos, neg = sampler.sample(100)
        existing = set(map(tuple, self.graph.edge_index.T.tolist()))
        self.assertEqual(pos.shape, neg.shape)
        for u, v in neg.T.tolist():
            self.assertNotEqual(u, v)
            self.assertNotIn((u, v), existing)
            self.assertNotIn((v, u), existing)

    def test_reject_overlapping_masks(self):
        masks = {name: torch.tensor([True, False]) for name in ("train", "val", "test")}
        with self.assertRaises(ValueError):
            validate_splits(torch.tensor([0, 0]), masks)

    def test_encoders_only_accept_graph_information(self):
        self.assertEqual(set(GraphInputs.__dataclass_fields__), {"base", "structural", "edge_index", "degree"})
        for method in ("gcn", "gat", "gin", "sage", "pna", "ours", "ours_uniform3"):
            with self.subTest(method=method):
                torch.manual_seed(3)
                model = make_model(method, self.graph).eval()
                result = model(self.graph)
                self.assertEqual(result.shape, (64, 8))
                self.assertTrue(torch.isfinite(result).all())

    def test_test_labels_cannot_affect_classifier_selection_or_predictions(self):
        rng = np.random.RandomState(7)
        embedding = rng.normal(size=(60, 8)).astype(np.float32)
        y = torch.arange(60) % 3
        masks = {name: torch.zeros(60, dtype=torch.bool) for name in ("train", "val", "test")}
        for i, name in enumerate(masks):
            masks[name][20*i:20*(i+1)] = True
        changed = y.clone()
        changed[masks["test"]] = (changed[masks["test"]] + 1) % 3
        first, first_pred = linear_probes(embedding, y, masks)
        second, second_pred = linear_probes(embedding, changed, masks)
        self.assertEqual(first["tuned"]["C"], second["tuned"]["C"])
        for key in first_pred:
            np.testing.assert_array_equal(first_pred[key], second_pred[key])


if __name__ == "__main__":
    unittest.main()
