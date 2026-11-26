"""Check channel identity, shared initialization, zero controls and feature gradients."""
import unittest

import numpy as np
import torch
from torch_geometric.data import Data

from encoders import BCSkip, Geometry13, SkipLandmarkEncoder, Downstream13, shared_state
from data import GraphInputs
from run import cases, read_features, select


class ProtocolTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(71)
        self.n = 12
        self.edges = torch.stack((torch.arange(self.n), torch.roll(torch.arange(self.n), 1)))
        self.base = torch.ones(self.n, 2)
        self.structural = torch.randn(self.n, 13)
        self.positions = torch.randn(self.n, 7)

    def inputs(self, task, structural):
        if task == 'geometry':
            return (Data(x=torch.cat((self.base, structural), 1), edge_index=self.edges, positions=self.positions),)
        return (GraphInputs(self.base, structural, self.edges, torch.ones(self.n)), self.positions)

    def test_shared_weights_rng_and_zero_control(self):
        for task, legacy, expanded in (('geometry', BCSkip, Geometry13),
                                       ('downstream', SkipLandmarkEncoder, Downstream13)):
            torch.manual_seed(3); old = legacy(7); old_rng = torch.get_rng_state()
            torch.manual_seed(3); new = expanded(7); new_rng = torch.get_rng_state()
            torch.testing.assert_close(old_rng, new_rng, rtol=0, atol=0)
            for key, value in shared_state(new.state_dict()).items():
                torch.testing.assert_close(value, old.state_dict()[key], rtol=0, atol=0)
            padded = self.structural.clone(); padded[:, 3:] = 0
            old.eval(); new.eval()
            torch.testing.assert_close(old(*self.inputs(task, padded[:, :3])), new(*self.inputs(task, padded)),
                                       rtol=1e-5, atol=1e-7)
            self.assertEqual(sum(p.numel() for p in new.parameters()) - sum(p.numel() for p in old.parameters()), 5120)

    def test_all_channels_reach_backbone_and_gates(self):
        for task, constructor in (('geometry', Geometry13), ('downstream', Downstream13)):
            model = constructor(7).eval()
            model(*self.inputs(task, self.structural)).square().sum().backward()
            self.assertTrue(torch.all(model.layers[0].lin_l.weight.grad[:, 5:15].abs().sum(0) > 0))
            for gate in model.gates:
                self.assertTrue(torch.all(gate.weight.grad.abs().sum(0) > 0))
            model.zero_grad()
            padded = self.structural.clone(); padded[:, 3:] = 0
            model(*self.inputs(task, padded)).square().sum().backward()
            self.assertEqual(torch.count_nonzero(model.layers[0].lin_l.weight.grad[:, 5:15]).item(), 0)
            for gate in model.gates:
                self.assertEqual(torch.count_nonzero(gate.weight.grad[:, 3:]).item(), 0)

    def test_all_historical_inputs(self):
        for case in cases(range(5)):
            matrix, positions, anchors, meta, provenance = read_features(*case)
            self.assertEqual(matrix.shape[1], 13)
            np.testing.assert_array_equal(select(matrix, 'EDC'), matrix[:, :3])
            np.testing.assert_array_equal(select(matrix, 'ALL13'), matrix)
            np.testing.assert_array_equal(select(matrix, 'EDC_zero13')[:, 3:], 0)
            self.assertEqual(positions.shape, (len(matrix), 500))


if __name__ == '__main__':
    unittest.main(verbosity=2)
