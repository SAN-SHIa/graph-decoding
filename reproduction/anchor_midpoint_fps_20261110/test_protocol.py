import importlib.util
from pathlib import Path
import unittest

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import shortest_path

import core


def graph(n, edges):
    a = sp.csr_matrix((np.ones(len(edges)), np.array(edges).T), shape=(n, n)) if edges else sp.csr_matrix((n, n))
    return a.maximum(a.T).tocsr()


def reference(a, count, seed, policy):
    distances = shortest_path(a, directed=False, unweighted=True)
    priority = core.priority_for(a.shape[0], seed)
    rank = np.argsort(priority)
    ids = [int(priority[0])]
    while len(ids) < count:
        if policy == 'random':
            ids.append(int(priority[len(ids)])); continue
        near = distances[ids].min(0)
        candidate = int(priority[np.argmax(near[priority])])
        current = candidate
        if policy == 'midpoint':
            for _ in range(int(near[candidate]) // 2):
                valid = [v for v in range(a.shape[0]) if a[current, v] and near[v] == near[current]-1]
                current = min(valid, key=lambda v: rank[v])
        ids.append(current)
    return np.array(ids), distances[ids].T.astype(np.int32)


class ProtocolTests(unittest.TestCase):
    def test_all_distances_and_selections(self):
        cases = [graph(1, []), graph(12, [(i, i+1) for i in range(11)]),
                 graph(12, [(i, (i+1) % 12) for i in range(12)]),
                 graph(9, [(i, j) for i in range(9) for j in range(i) if i-j == 3 or (i-j == 1 and i//3 == j//3)]),
                 sp.csr_matrix(np.ones((10, 10))-np.eye(10))]
        for a in cases:
            for seed in range(4):
                for policy in core.POLICIES:
                    ids, hops = core.select(a, a.shape[0], seed, policy)
                    wanted, raw = reference(a, len(ids), seed, policy)
                    np.testing.assert_array_equal(ids, wanted)
                    np.testing.assert_array_equal(hops, raw)
                    trace = core.verify_trace(a, ids, hops, seed, policy)
                    self.assertEqual(len(trace), len(ids))
                    self.assertEqual(core.coverage(a, ids, hops)['max_hops'], 0)
                    sub, _ = core.select(a, max(1, len(ids)//2), seed, policy)
                    np.testing.assert_array_equal(sub, ids[:len(sub)])

    def test_legacy_fps_exact(self):
        path = Path(__file__).resolve().parents[1] / 'anchor_fps_20261028/core.py'
        spec = importlib.util.spec_from_file_location('legacy_fps_test', path)
        old = importlib.util.module_from_spec(spec); spec.loader.exec_module(old)
        a = graph(20, [(i, i+1) for i in range(19)] + [(0, 7), (3, 15)])
        for seed in range(3):
            ids, hops = core.select(a, 12, seed, 'fps')
            old_ids, old_hops, _ = old.select_fps(a, 12, seed)
            np.testing.assert_array_equal(ids, old_ids)
            np.testing.assert_array_equal(hops, old_hops)

    def test_rounding_and_no_duplicates(self):
        a = graph(12, [(i, i+1) for i in range(11)])
        ids, hops = core.select(a, 12, 4, 'midpoint')
        trace = core.verify_trace(a, ids, hops, 4, 'midpoint')
        self.assertTrue(any(t['retreat'] > 0 for t in trace))
        for t in trace[1:]:
            self.assertEqual(t['retreat'], t['distance_before']//2)
            self.assertGreaterEqual(t['distance_before']-t['retreat'], 1)
        self.assertEqual(len(set(ids)), 12)

    def test_permutation_and_rng(self):
        np.random.seed(42); before = np.random.get_state()
        a = graph(9, [(i, i+1) for i in range(8)])
        ids, hops = core.select(a, 9, 1, 'midpoint')
        cids, ch = core.canonical(ids, hops, 1)
        rids, rh = core.select(a, 9, 1, 'random')
        np.testing.assert_array_equal(cids, rids)
        np.testing.assert_array_equal(core.positions(ch), core.positions(rh))
        after = np.random.get_state()
        np.testing.assert_array_equal(before[1], after[1]); self.assertEqual(before[2:], after[2:])

    def test_rejections(self):
        a = sp.eye(4, format='csr')
        for policy in core.POLICIES:
            with self.assertRaises(ValueError): core.select(a, 2, 0, policy)
        for count in [0, 6]:
            with self.assertRaises(ValueError): core.select(sp.csr_matrix(np.ones((5, 5))), count, 0, 'midpoint')


if __name__ == '__main__':
    unittest.main()
