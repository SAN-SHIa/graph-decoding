"""Score held-out geometry nodes only for policies already selected by validation."""
import csv
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import torch

PROJECT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(PROJECT/'task'))
from geoand.evaluation.metrics import dG

BATCH=PROJECT/'task/geoand/outputs/anchor_power13_geometry_20261019'


def main():
    torch.set_num_threads(1)
    assert json.loads((BATCH/'status.json').read_text())['status']=='complete'
    assert json.loads((BATCH/'fresh_audit.json').read_text())['passed']
    source=BATCH/'selection.json';selection=json.loads(source.read_text());assert selection['uses_test'] is False
    choices={'best_validation':selection['best_validation']['policy'],
             'smallest_budget_within_5pct':selection['smallest_budget_within_5pct']['policy']}
    config=json.loads((BATCH/'config.json').read_text());reference=Path(config['reference'])
    with (BATCH/'validation_summary.csv').open() as f:
        conditions=sorted({(r['dataset'],r['graph']) for r in csv.DictReader(f)})
    rows=[];runs=[]
    for policy in dict.fromkeys(choices.values()):
        for dataset,graph in conditions:
            batch=[]
            for seed in config['seeds']:
                prepared=torch.load(reference/dataset/f'seed{seed}'/'prepared.pt',map_location='cpu',weights_only=False)
                idx=prepared['indices']['test'];assert len(idx)>0
                folder=BATCH/dataset/f'seed{seed}'/graph/policy
                with np.load(folder/'predictions.npz') as data:
                    prediction=torch.from_numpy(data['reconstruction'].copy())
                target=torch.as_tensor(prepared['x'],dtype=torch.float32)
                value=float(dG(target[idx],prediction[idx]));assert np.isfinite(value)
                batch.append(value)
                runs.append(dict(policy=policy,dataset=dataset,graph=graph,seed=seed,test_nodes=len(idx),test_dG=value))
            rows.append(dict(policy=policy,dataset=dataset,graph=graph,test_dG_mean=float(np.mean(batch)),
                test_dG_std=float(np.std(batch,ddof=1)),n_seeds=3))
    payload=dict(selection_source=str(source),selection_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                 test_used_to_choose_policies=False,refit_on_validation=False,choices=choices,summary=rows,runs=runs)
    (BATCH/'selected_test.json').write_text(json.dumps(payload,ensure_ascii=False,indent=2)+'\n')
    with (BATCH/'selected_test_summary.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    print(json.dumps(dict(choices=choices,checked_seed_results=len(runs)),ensure_ascii=False))


if __name__=='__main__':main()
