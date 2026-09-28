"""Port equivalence, directed-distance caching, and final-checkpoint evaluation."""
import importlib.util
import logging
import json
from types import SimpleNamespace
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import shortest_path
import torch
from torch_geometric.data import Data
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'task'))
import geoand.cli as cli
import geoand.training.loop as loop
from geoand.training import data as tdata
from geoand.runtime import logging as rtlog
from geoand.models.baselines import GAT, GIN, Net, node_identifiers
from geoand.training.recovery import proposed_embedding, proposed_distances
spec = importlib.util.spec_from_file_location('original_recovery', ROOT/'gnnrecover/gnn_utils.py')
original = importlib.util.module_from_spec(spec)
spec.loader.exec_module(original)


class RecoveryTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        rng = np.random.RandomState(4)
        self.xy = rng.normal(size=(12, 2)).astype(np.float32)
        adjacency = (rng.uniform(size=(12, 12)) < .4).astype(float)
        for i in range(12):
            adjacency[i, (i // 6)*6 + (i+1)%6] = 1
        np.fill_diagonal(adjacency, 0)
        self.A = csr_matrix(adjacency)
        self.edges = torch.from_numpy(np.array(self.A.nonzero())).long()

    def test_architecture_and_gradients_match_original(self):
        for cls in (GAT, GIN, Net):
            torch.manual_seed(7)
            actual = cls() if cls is Net else cls(4)
            torch.manual_seed(7)
            ref_cls = getattr(original, cls.__name__)
            expected = ref_cls() if cls is Net else ref_cls(4)
            data = torch.randn(1) if cls is Net else Data(x=torch.randn(12, 6), edge_index=self.edges)
            torch.manual_seed(8)
            left = actual(data)
            torch.manual_seed(8)
            right = expected(data)
            torch.testing.assert_close(left, right, rtol=0, atol=0)
            left.square().sum().backward()
            right.square().sum().backward()
            for p, q in zip(actual.parameters(), expected.parameters()):
                torch.testing.assert_close(p.grad, q.grad, rtol=0, atol=0)

    def test_identifiers_match_eye(self):
        torch.manual_seed(42)
        expected = torch.eye(12)[:, torch.randperm(12)[:4]]
        torch.manual_seed(42)
        torch.testing.assert_close(node_identifiers(12, 4, 'cpu'), expected, rtol=0, atol=0)

    def test_cached_distances_and_embedding_match_original(self):
        for disconnected in (False, True):
            A = self.A.copy()
            if disconnected:
                dense = A.toarray()
                dense[:6, 6:] = dense[6:, :6] = 0
                A = csr_matrix(dense)
            pr = np.linspace(.2, 1.8, 12)
            deg = np.diff(A.indptr)
            fr, to = A.nonzero()
            selected = np.array([0, 3, 7, 10])
            with patch('geoand.training.recovery.stationary', return_value=pr):
                distances = proposed_distances(A)
            with patch.object(original.np.random, 'choice', return_value=selected):
                reference = original.reconstruct_full(2, deg, pr, 12, 4, fr, to)
            actual = proposed_embedding(torch.from_numpy(distances), selected).numpy()
            # Eigenvector signs are arbitrary; Gram matrices must agree.
            np.testing.assert_allclose(actual@actual.T, reference@reference.T, atol=1e-5, rtol=2e-5)

    def test_checkpoint_reproduces_final_eval(self):
        for architecture in ('gat', 'gin', 'proposed'):
            with self.subTest(architecture=architecture), tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp)/'training.csv'
                aligned, score, scales = loop.run_training(
                    12, self.xy, torch.arange(8), self.edges, torch.zeros(12, 3), self.A,
                    'TOY', {'epochs': 2, 'lr': .002}, {}, 5, device='cpu', architecture=architecture,
                    landmarks=4, history_path=path, return_all_scales=True)
                self.assertTrue(np.isfinite(score))
                self.assertEqual(scales, ())
                checkpoint = torch.load(path.with_suffix('.pt'), weights_only=True)
                model = {'gat': lambda: GAT(input_dim=5), 'gin': lambda: GIN(input_dim=5), 'proposed': Net}[architecture]().eval()
                model.load_state_dict(checkpoint['model_state_dict'])
                with np.load(path.with_suffix('.npz')) as saved, torch.no_grad():
                    if architecture == 'proposed':
                        rec = torch.from_numpy(saved['rec_orig'])*model(torch.tensor([(12-3000)/3000])).sqrt()
                    else:
                        rec = model(Data(x=torch.from_numpy(saved['input_fields']), edge_index=self.edges))
                    np.testing.assert_array_equal(rec.numpy(), saved['reconstruction'])
                    self.assertEqual(checkpoint['lr'], .002)
                    if architecture != 'proposed':
                        self.assertEqual(saved['input_fields'].shape, (12, 5))
                        self.assertEqual(checkpoint['input_features'], 'global_local')
                self.assertEqual(len(path.read_text().splitlines()), 3)


    def test_comparison_records_disconnected_baseline_and_continues(self):
        import geoand.compare_recovery as compare_recovery
        dense = self.A.toarray()
        dense[:6, 6:] = dense[6:, :6] = 0
        A = csr_matrix(dense)
        edges = torch.from_numpy(np.array(A.nonzero())).long()
        with tempfile.TemporaryDirectory() as tmp, \
             patch.object(tdata, 'prepare_data', return_value=(self.xy, torch.arange(8), np.zeros((12,12)), 12)), \
             patch.object(tdata, 'prepare_eball_features', return_value=(A, edges, torch.zeros(12,3))), \
             patch.object(tdata, 'prepare_knn_features', return_value=(A, edges, torch.zeros(12,3))):
            args = SimpleNamespace(output=tmp, device='cpu', seed=0, n=12, dataset='toy',
                                   K=3, epochs=1, landmarks=4, methods=['uniform','bc_skip','gat','proposed','gin'])
            compare_recovery.run(args)
            unsupported = json.loads((Path(tmp)/'unsupported.json').read_text())
            self.assertEqual(len(unsupported), 2)
            self.assertEqual({r['architecture'] for r in unsupported}, {'bc_skip'})
            import csv
            with (Path(tmp)/'metrics.csv').open() as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(len(rows), 8)
            self.assertEqual({r['architecture'] for r in rows}, {'uniform','gat','proposed','gin'})
            self.assertEqual((Path(tmp)/'status.txt').read_text().strip(), 'complete')


    def test_gat_gin_use_exact_uniform_input_every_epoch(self):
        from geoand.models import GraphSAGE_UniformScale
        density = torch.arange(36, dtype=torch.float32).reshape(12, 3) / 10
        captures = {}
        for architecture, cls in [('uniform', GraphSAGE_UniformScale), ('gat', GAT), ('gin', GIN)]:
            original_forward = cls.forward
            seen = []
            def capture(model, data, *args, **kwargs):
                seen.append(data.x.detach().cpu().clone())
                return original_forward(model, data, *args, **kwargs)
            with patch.object(cls, 'forward', capture), \
                 patch('geoand.models.baselines.node_identifiers', side_effect=AssertionError('random identifiers forbidden')), \
                 patch.object(rtlog, 'logger', logging.getLogger('test')):
                loop.run_training(12, self.xy, torch.arange(8), self.edges, density, self.A,
                                  'TOY', {'epochs': 2, 'lr': .002}, {}, 5, device='cpu',
                                  architecture=architecture, input_features='global_local',
                                  return_all_scales=True)
            captures[architecture] = seen
        expected = captures['uniform'][0]
        self.assertEqual(expected.shape, (12, 5))
        self.assertEqual(expected[0,0].item(), int(tdata.calculate_average_degree(self.A)))
        torch.testing.assert_close(expected[:,2:], density, rtol=0, atol=0)
        for seen in captures.values():
            self.assertEqual(len(seen), 3)  # two training forwards plus final evaluation
            for fields in seen:
                torch.testing.assert_close(fields, expected, rtol=0, atol=0)


if __name__ == '__main__':
    unittest.main()
