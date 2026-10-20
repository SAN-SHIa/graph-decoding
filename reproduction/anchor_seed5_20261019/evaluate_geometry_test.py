"""Held-out geometry scoring after validation selection, with five paired seeds."""
import json
from pathlib import Path
import sys

import common as shared
import numpy as np
import torch
sys.path.insert(0,str(shared.PROJECT/'task'))
from geoand.evaluation.metrics import dG

BATCH=shared.PROJECT/'task/geoand/outputs/anchor_seed5_geometry_20261019'


def main():
    torch.set_num_threads(1)
    assert json.loads((BATCH/'status.json').read_text())['status']=='complete'
    assert json.loads((BATCH/'fresh_and_reference_audit.json').read_text())['passed']
    source=BATCH/'selection.json';selection=json.loads(source.read_text());assert selection['uses_test'] is False
    choices=dict(best_validation=selection['best_validation']['policy'],focal_power='power2_3',focal_sqrt='sqrt20')
    config=json.loads((BATCH/'config.json').read_text());old=Path(config['reference'])
    prepared_reference=Path(json.loads((old/'config.json').read_text())['reference'])
    runs=[]
    for dataset in config['datasets']:
        for seed in shared.ALL_SEEDS:
            if seed<3:
                prepared=torch.load(prepared_reference/dataset/f'seed{seed}'/'prepared.pt',map_location='cpu',weights_only=False)
                x=prepared['x'];indices={k:v.numpy() for k,v in prepared['indices'].items()}
                supported=[tag for tag,g in prepared['graphs'].items() if g['components']==1];root=old
            else:
                group=BATCH/dataset/f'seed{seed}'
                meta=json.loads((group/'dataset.json').read_text())
                with np.load(group/'graph_inputs.npz') as saved:
                    x=saved['coordinates'].copy();indices={k:saved[k+'_indices'].copy() for k in ['train','val','test']}
                supported=[tag for tag,g in meta['graphs'].items() if g['components']==1];root=BATCH
            assert not np.intersect1d(indices['test'],indices['train']).size
            assert not np.intersect1d(indices['test'],indices['val']).size
            truth=torch.as_tensor(x,dtype=torch.float32);idx=torch.from_numpy(indices['test'])
            for tag in supported:
                for policy in dict.fromkeys(choices.values()):
                    with np.load(root/dataset/f'seed{seed}'/tag/policy/'predictions.npz') as saved:
                        prediction=torch.from_numpy(saved['reconstruction'].copy())
                    value=float(dG(truth[idx],prediction[idx]));assert np.isfinite(value)
                    runs.append(dict(policy=policy,dataset=dataset,graph=tag,seed=seed,test_dG=value))
    rows=[]
    for policy in dict.fromkeys(choices.values()):
        conditions=sorted({(r['dataset'],r['graph']) for r in runs})
        for dataset,tag in conditions:
            rr=[r for r in runs if r['policy']==policy and r['dataset']==dataset and r['graph']==tag]
            assert sorted(r['seed'] for r in rr)==shared.ALL_SEEDS
            rows.append(dict(policy=policy,dataset=dataset,graph=tag,n=5,
                test_dG_mean=float(np.mean([r['test_dG'] for r in rr])),test_dG_std=float(np.std([r['test_dG'] for r in rr],ddof=1))))
    shared.write_json(BATCH/'selected_test.json',dict(test_used_to_select=False,refit_on_validation=False,
        selection_sha256=shared.sha(source),script_sha256=shared.sha(Path(__file__)),choices=choices,summary=rows,runs=runs))
    shared.write_csv(BATCH/'selected_test_summary.csv',rows)
    print(json.dumps(dict(choices=choices,checked_seed_results=len(runs)),ensure_ascii=False))


if __name__=='__main__':main()
