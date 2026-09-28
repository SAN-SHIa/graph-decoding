"""GeoAnD-package equivalents of the two port-exactness tests frozen in the
root test_protocol.py (which loads the pre-refactor src/utils/model.py path).

The root file is covered by the frozen downstream code_sha256 check and must
stay byte-identical with the bc_round2_20260915 anchor; these relocated
checks assert the same properties against geoand/models.py.

Run: .venv/bin/python -B downstream_task/port_checks/test_port_exactness.py
"""
import importlib.util
from pathlib import Path
import sys
import unittest

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import networkx as nx
import numpy as np
import torch
from torch_geometric.data import Data

from data import make_inputs
from models import Ours, OursUniform3

ROOT = Path(__file__).resolve().parents[1]


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class PortExactnessTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        graph = nx.barabasi_albert_graph(64, 3, seed=9)
        edges = np.array(list(graph.edges())).T
        cls.graph = make_inputs(torch.tensor(edges), 64)

    def test_original_ours_port_is_exact_at_dim_two(self):
        source = load_module(ROOT.parent / "geoand" / "models.py", "original_model")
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
        source = load_module(ROOT.parent / "geoand" / "models.py", "current_model")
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


if __name__ == "__main__":
    unittest.main(verbosity=2)
