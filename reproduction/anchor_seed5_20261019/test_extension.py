"""Protect exact five-seed merging and runtime-independent scientific identity."""
import copy
import csv
import json
import math
from pathlib import Path
import tempfile
import unittest

import common


class ExtensionTests(unittest.TestCase):
    def records(self,folder):
        rows=[]
        for seed in [4,0,3,2,1]:
            path=folder/f'seed{seed}.json';path.write_text('{}')
            probes={protocol:{split:dict(accuracy=(seed+1)/10,macro_f1=(seed+1)/20)
                for split in ['val','test']} for protocol in ['tuned','author']}
            rows.append(dict(result=dict(dataset='toy',seed=seed,policy='sqrt20',landmarks=37,probes=probes),
                reused=seed<3,path=str(path)))
        return rows

    def test_merge_exact_five_seeds_not_three_or_seven(self):
        with tempfile.TemporaryDirectory() as temp:
            folder=Path(temp);rows=self.records(folder)
            common.summarize_downstream(folder,dict(datasets=['toy'],policies=['sqrt20']),rows)
            with (folder/'summary.csv').open() as f:summary=list(csv.DictReader(f))
            self.assertEqual(len(summary),2)
            for row in summary:
                self.assertEqual(int(row['n']),5)
                self.assertAlmostEqual(float(row['val_accuracy_mean']),.3)
                self.assertAlmostEqual(float(row['val_accuracy_std']),math.sqrt(.025))
            self.assertFalse(json.loads((folder/'selection.json').read_text())['uses_test'])

    def test_duplicate_seed_cannot_replace_missing_seed(self):
        with tempfile.TemporaryDirectory() as temp:
            folder=Path(temp);rows=self.records(folder)
            rows[0]['result']['seed']=3
            with self.assertRaises(AssertionError):
                common.summarize_downstream(folder,dict(datasets=['toy'],policies=['sqrt20']),rows)

    def test_runtime_devices_do_not_change_scientific_identity(self):
        config=dict(output='/first',devices=['cuda:1'],workers=3,policies=['sqrt20'],all_seeds=[0,1,2,3,4],epochs=400)
        moved=copy.deepcopy(config);moved.update(output='/second',devices=['cuda:3'],workers=6)
        self.assertEqual(common.identify(config),common.identify(moved))
        moved['epochs']=100
        self.assertNotEqual(common.identify(config),common.identify(moved))


if __name__=='__main__':unittest.main()
