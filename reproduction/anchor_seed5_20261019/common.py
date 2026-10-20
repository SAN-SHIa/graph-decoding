"""Shared bookkeeping for adding seeds without changing numerical training."""
import csv
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil

import numpy as np

HERE=Path(__file__).resolve().parent
PROJECT=HERE.parents[1]
RULE_FILE=PROJECT/'task/downstream_task/anchor_ratio/budget_rules.py'
spec=importlib.util.spec_from_file_location('seed5_budget_rules',RULE_FILE)
rules=importlib.util.module_from_spec(spec);spec.loader.exec_module(rules)
POLICIES=rules.SQRT_POWER_POLICIES
ALL_SEEDS=[0,1,2,3,4]
NEW_SEEDS=[3,4]
DATASETS=['Cora','CiteSeer','PubMed','Photo']


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path,value):
    path=Path(path);tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n');tmp.replace(path)


def write_csv(path,rows):
    with Path(path).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def own_hashes():
    paths=[HERE/name for name in ['common.py','downstream.py','geometry.py','PLAN.md']]
    paths.append(RULE_FILE)
    return {str(p):sha(p) for p in paths}


def check_own(config):
    assert own_hashes()==config['driver_hashes'],'Seed-extension driver changed after launch'


def identify(config):
    identity={k:v for k,v in config.items() if k not in ['output','devices','workers']}
    return hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()


def initialize_output(output,config,resume,source_files,root):
    output.mkdir(parents=True,exist_ok=True)
    manifest=output/'config.json'
    config['experiment_id']=identify(config)
    if manifest.exists():
        assert resume and json.loads(manifest.read_text())['experiment_id']==config['experiment_id'],'Resume needs matching scientific identity'
    else:
        write_json(manifest,config)
    for p in source_files:
        dest=output/'source/original'/p.relative_to(root)
        dest.parent.mkdir(parents=True,exist_ok=True)
        if not dest.exists():shutil.copy2(p,dest)
        else:assert sha(p)==sha(dest)
    for path in config['driver_hashes']:
        p=Path(path);dest=output/'source/extension'/p.name;dest.parent.mkdir(parents=True,exist_ok=True)
        if not dest.exists():shutil.copy2(p,dest)
        else:assert sha(p)==sha(dest)
    return config


def summarize_downstream(output,config,records):
    metrics=[]
    for item in records:
        result=item['result']
        for protocol in ['tuned','author']:
            probes=result['probes'][protocol]
            row=dict(dataset=result['dataset'],seed=result['seed'],policy=result['policy'],protocol=protocol,
                reused_reference=item['reused'],source_result=item['path'],anchors=result['landmarks'])
            for split in ['val','test']:
                for name in ['accuracy','macro_f1']:row[split+'_'+name]=probes[split][name]
            metrics.append(row)
    write_csv(output/'all_metrics.csv',metrics)
    summary=[]
    for protocol in ['tuned','author']:
        for policy in config['policies']:
            for dataset in config['datasets']:
                rows=[r for r in metrics if r['protocol']==protocol and r['policy']==policy and r['dataset']==dataset]
                assert sorted(r['seed'] for r in rows)==ALL_SEEDS
                row=dict(protocol=protocol,policy=policy,label=rules.LABELS[policy],dataset=dataset,n=5,anchors=rows[0]['anchors'])
                for name in ['val_accuracy','val_macro_f1','test_accuracy','test_macro_f1']:
                    values=[r[name] for r in rows];row[name+'_mean']=float(np.mean(values));row[name+'_std']=float(np.std(values,ddof=1))
                summary.append(row)
    write_csv(output/'summary.csv',summary)
    ranking=[]
    for policy in config['policies']:
        rows=[r for r in summary if r['protocol']=='tuned' and r['policy']==policy]
        ranking.append(dict(policy=policy,label=rules.LABELS[policy],mean_anchors=float(np.mean([r['anchors'] for r in rows])),
            validation_accuracy=float(np.mean([r['val_accuracy_mean'] for r in rows])),
            validation_macro_f1=float(np.mean([r['val_macro_f1_mean'] for r in rows]))))
    write_json(output/'selection.json',dict(uses_test=False,ranking=ranking,
        best_validation_accuracy=max(ranking,key=lambda r:r['validation_accuracy']),
        best_validation_macro_f1=max(ranking,key=lambda r:r['validation_macro_f1'])))
    provenance=[dict(path=r['path'],reused=r['reused'],sha256=sha(r['path'])) for r in records]
    write_json(output/'result_provenance.json',provenance)


def utc_now():
    return datetime.now(timezone.utc).isoformat()
