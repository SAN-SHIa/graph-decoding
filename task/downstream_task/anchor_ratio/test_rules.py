"""Guard rounding semantics and validation-only rule nomination."""
import copy
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import run


class RuleTests(unittest.TestCase):
    def test_actual_dataset_counts(self):
        expected = {
            2485: (500,1000,49,121,124,248,497,997),
            2120: (500,1000,46,121,106,212,424,921),
            19717: (500,1000,140,196,985,1971,3943,2809),
            7487: (500,1000,86,144,374,748,1497,1731),
        }
        for n, counts in expected.items():
            self.assertEqual(tuple(run.count_for(p,n) for p in run.ORIGINAL_POLICIES),counts)

    def test_added_rules_exact_integer_boundaries(self):
        for n in (2,8,64,2485,2120,19717,7487):
            for policy in run.ADDITIONAL_POLICIES:
                m=run.count_for(policy,n)
                self.assertTrue(1<=m<=n)
                if m==n:
                    continue
                if policy.startswith('sqrt'):
                    target=int(policy[4:])**2*n
                    self.assertTrue((m-1)**2<target<=m*m)
                elif policy.startswith('power'):
                    p,q=map(int,policy[5:].split('_'))
                    self.assertTrue((m-1)**q<n**p<=m**q)
                else:
                    self.assertEqual(m,int(policy))
        self.assertEqual(run.count_for('power2_3',1000),100)
        self.assertEqual(run.count_for('power2_3',1001),101)
        self.assertEqual(run.count_for('sqrt15',2500),750)
        self.assertEqual(run.count_for('sqrt15',2501),751)
        self.assertEqual(run.count_for('sqrt1',2500),50)
        self.assertEqual(run.count_for('sqrt1',2501),51)
        for p,q in ((3,5),(2,3),(3,4),(4,5),(5,6),(9,10)):
            n=2**q
            self.assertEqual(run.count_for(f'power{p}_{q}',n),2**p)
            self.assertEqual(run.count_for(f'power{p}_{q}',n+1),2**p+1)

    def test_caps_and_rounding_boundaries(self):
        self.assertEqual(run.count_for('log2sq',4095),121)
        self.assertEqual(run.count_for('log2sq',4096),144)
        self.assertEqual(run.count_for('sqrt20',2500),1000)
        self.assertEqual(run.count_for('sqrt20',2501),1001)
        self.assertEqual(run.count_for('n20',2),1)
        self.assertEqual(run.count_for('1000',64),64)
        for p in run.POLICIES:
            self.assertTrue(1<=run.count_for(p,8)<=8)
        with self.assertRaises(ValueError):
            run.count_for('unknown',2000)
        with self.assertRaises(ValueError):
            run.count_for('500',True)

    def test_selection_ignores_test_metrics(self):
        config=dict(datasets=['a','b'],policies=['500','1000','sqrt'])
        rows=[]
        for d in config['datasets']:
            for p,acc,f1 in [('500',.80,.75),('1000',.803,.77),('sqrt',.70,.60)]:
                rows.append(dict(protocol='tuned',method='geoand_'+p,dataset=d,
                    val_accuracy_mean=acc,val_macro_f1_mean=f1,test_accuracy_mean=0.,test_macro_f1_mean=0.))
        with patch.object(run,'load_graph',return_value=(SimpleNamespace(num_nodes=5000),None,None,None)):
            original=run.select_by_validation(config,rows)
            changed=copy.deepcopy(rows)
            for row in changed:
                row['test_accuracy_mean']=10000. if row['method']=='geoand_sqrt' else -10000.
                row['test_macro_f1_mean']=10000. if row['method']=='geoand_sqrt' else -10000.
            self.assertEqual(original,run.select_by_validation(config,changed))
        self.assertEqual(original['best_validation_accuracy']['policy'],'1000')
        self.assertEqual(original['best_validation_macro_f1']['policy'],'1000')
        self.assertEqual(original['smallest_budget_within_0_5pp']['policy'],'500')
        self.assertFalse(original['uses_test'])


if __name__=='__main__':
    unittest.main()
