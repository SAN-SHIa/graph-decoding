"""Protect seed-level uncertainty from accidental condition-level replication."""
import math
import unittest

import analyze


class StatisticsTests(unittest.TestCase):
    def test_five_paired_seed_t_interval(self):
        result=analyze.ci([0,1,2,3,4])
        expected_half=2.7764451051977987*math.sqrt(2.5)/math.sqrt(5)
        self.assertEqual(result['n'],5)
        self.assertAlmostEqual(result['mean'],2)
        self.assertAlmostEqual(result['sd'],math.sqrt(2.5))
        self.assertAlmostEqual(result['ci95_low'],2-expected_half)
        self.assertAlmostEqual(result['ci95_high'],2+expected_half)

    def test_graph_conditions_cannot_be_counted_as_extra_seeds(self):
        with self.assertRaises(AssertionError):analyze.ci(list(range(20)))

    def test_zero_variance_has_point_interval(self):
        result=analyze.ci([1,1,1,1,1])
        self.assertEqual(result['ci95_low'],1)
        self.assertEqual(result['ci95_high'],1)


if __name__=='__main__':unittest.main()
