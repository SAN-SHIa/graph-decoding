"""Validate exact high-budget rounding, old-rule preservation and capped aliases."""
import math
import unittest
import numpy as np
import budget_rules as rules

class BudgetTests(unittest.TestCase):
    def test_old_rules_unchanged(self):
        for n in [2,17,2120,2485,2490,4900,5000,7487,19717]:
            for policy in rules.OLD_POLICIES:
                self.assertEqual(rules.count_for(policy,n),rules.old.count_for(policy,n))
    def test_exact_rounding_and_full_boundary(self):
        for n in [2,17,2120,2485,2490,4900,5000,7487,19717]:
            for policy in rules.NEW_POLICIES:
                m=rules.count_for(policy,n)
                self.assertTrue(1<=m<=n)
                if policy.startswith('sqrt'):
                    target=int(policy[4:])**2*n
                    if m<n:self.assertTrue((m-1)**2<target<=m*m)
                    else:self.assertTrue(target>(n-1)**2)
                else:
                    a,b=map(int,policy[5:].split('_'));self.assertTrue((m-1)**b<n**a<=m**b)
            self.assertEqual(rules.count_for('power1_1',n),n)
    def test_aliases_and_nested_full_set(self):
        self.assertEqual(len(set(rules.canonical_budgets(2485).values())),5)
        self.assertEqual(len(set(rules.canonical_budgets(4900).values())),7)
        for n in [2485,5000,19717]:
            mapping=rules.canonical_budgets(n)
            for p,q in mapping.items():self.assertEqual(rules.count_for(p,n),rules.count_for(q,n))
            for seed in [0,1,2,3,4]:
                full=np.random.RandomState(seed).choice(n,n,replace=False)
                for p in rules.NEW_POLICIES:
                    m=rules.count_for(p,n)
                    np.testing.assert_array_equal(full[:m],np.random.RandomState(seed).choice(n,m,replace=False))
    def test_5000_budget_schedule(self):
        self.assertEqual([rules.count_for(p,5000) for p in rules.NEW_POLICIES],
                         [2829,3536,4243,4950,3267,4217,4592,5000])

if __name__=='__main__':unittest.main()
