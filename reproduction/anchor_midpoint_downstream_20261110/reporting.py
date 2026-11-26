"""Summaries and explicit historical-baseline comparison, no model selection."""
import csv
import json
from pathlib import Path
import numpy as np


def write_csv(path, rows):
    if rows:
        with path.open('w', newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def summarize_results(config):
    root=Path(config['output']); results=[]; rows=[]; resources=[]
    policies=('random','fps','midpoint')
    for dataset in config['datasets']:
        for seed in config['seeds']:
            for policy in policies:
                p=root/dataset/f'seed{seed}'/policy/'result.json'
                if not p.exists():continue
                r=json.loads(p.read_text());assert r['experiment_id']==config['experiment_id']
                results.append(r)
                for probe in ('tuned','author'):
                    q=r['probes'][probe]
                    rows.append(dict(dataset=dataset,seed=seed,policy=policy,probe=probe,C=q['C'],converged=q['converged'],
                        val_accuracy=q['val']['accuracy']*100,val_macro_f1=q['val']['macro_f1']*100,
                        test_accuracy=q['test']['accuracy']*100,test_macro_f1=q['test']['macro_f1']*100))
                a=r['anchors']
                resources.append(dict(dataset=dataset,seed=seed,policy=policy,
                    max_nearest_hops=a['max_nearest_anchor_hops'],mean_nearest_hops=a['mean_nearest_anchor_hops'],
                    preprocessing_seconds=a['preprocessing_seconds'],training_seconds=r['details']['training_seconds'],
                    moved_selections=a.get('moved_selections',0)))
    actual=len(results);expected=len(config['datasets'])*len(config['seeds'])*3
    (root/'progress.json').write_text(json.dumps(dict(completed=actual,expected=expected),indent=2))
    write_csv(root/'per_seed.csv',rows);write_csv(root/'resources.csv',resources)
    metrics=('test_accuracy','test_macro_f1','val_accuracy','val_macro_f1');summary=[];paired=[]
    for dataset in config['datasets']:
        for probe in ('tuned','author'):
            for policy in policies:
                sub=[r for r in rows if (r['dataset'],r['probe'],r['policy'])==(dataset,probe,policy)]
                if not sub:continue
                row=dict(dataset=dataset,probe=probe,policy=policy,n=len(sub))
                for metric in metrics:
                    v=[r[metric] for r in sub];row[metric+'_mean']=float(np.mean(v))
                    row[metric+'_std']=float(np.std(v,ddof=1)) if len(v)>1 else None
                summary.append(row)
            for seed in config['seeds']:
                pair={r['policy']:r for r in rows if (r['dataset'],r['probe'],r['seed'])==(dataset,probe,seed)}
                if len(pair)!=3:continue
                for baseline in ('random','fps'):
                    row=dict(dataset=dataset,probe=probe,seed=seed,baseline=baseline)
                    for metric in metrics:row[metric+'_delta_pp']=pair['midpoint'][metric]-pair[baseline][metric]
                    paired.append(row)
    write_csv(root/'summary.csv',summary);write_csv(root/'paired_deltas.csv',paired)
    lines=['# Downstream Random / FPS / Midpoint FPS','',f'Completed {actual}/{expected}; see completion.json for audit status.',
           '',f"{config['landmarks']} anchors, {config['epochs']} epochs, Adam .004, 8D pure-edge-BCE encoder; fixed label split, seeds {config['seeds']}.",
           'All three methods freshly trained. Input columns follow selection order, matching the historical user table.',
           'Means ± sample SD are in percent; differences are percentage points. No significance claim from three fixed-split seeds.','']
    lookup={(r['dataset'],r['probe'],r['policy']):r for r in summary}
    for probe in ('tuned','author'):
        for metric,title in [('test_accuracy','Accuracy'),('test_macro_f1','Macro-F1')]:
            lines += [f'## {probe}: test {title}','',
                '| Dataset | n | Random | FPS | Midpoint FPS | Midpoint − Random (pp) | Midpoint − FPS (pp) |',
                '|---|---:|---:|---:|---:|---:|---:|']
            for dataset in config['datasets']:
                group=[lookup.get((dataset,probe,p)) for p in policies]
                if not all(group):continue
                def fmt(r):
                    sd=r[metric+'_std'];return f"{r[metric+'_mean']:.2f}"+(f" ± {sd:.2f}" if sd is not None else '')
                vals=[r[metric+'_mean'] for r in group]
                lines.append(f"| {dataset} | {'/'.join(str(r['n']) for r in group)} | {' | '.join(fmt(r) for r in group)} | {vals[2]-vals[0]:+.2f} | {vals[2]-vals[1]:+.2f} |")
            lines.append('')
    lines+=['## Coverage','', '| Dataset | Policy | n | Mean max hops | Mean nearest hops | Mean moved selections |',
            '|---|---|---:|---:|---:|---:|']
    for dataset in config['datasets']:
        for policy in policies:
            sub=[r for r in resources if (r['dataset'],r['policy'])==(dataset,policy)]
            if sub:
                vals=[np.mean([r[k] for r in sub]) for k in ('max_nearest_hops','mean_nearest_hops','moved_selections')]
                lines.append(f"| {dataset} | {policy} | {len(sub)} | "+' | '.join(f'{v:.4f}' for v in vals)+' |')
    # Compare new baselines to the actual saved results, not rounded table cells.
    old=root.parents[0]/'anchor_fps_20261028'; historic=[]
    if not config['smoke']:
        for r in results:
            if r['policy']=='midpoint':continue
            path=old/r['dataset']/f"seed{r['seed']}"/r['policy']/'result.json'
            previous=json.loads(path.read_text())
            for key in ('graph_sha256','fields_sha256','initial_weights_sha256'):
                assert r[key]==previous[key], (path,key)
            for key in ('position_sha256','raw_hops_sha256','landmark_nodes'):
                assert r['anchors'][key]==previous['anchors'][key], (path,key)
            for probe in ('tuned','author'):
                a=r['probes'][probe];b=previous['probes'][probe]
                historic.append(dict(dataset=r['dataset'],seed=r['seed'],policy=r['policy'],probe=probe,
                    test_accuracy_delta_pp=(a['test']['accuracy']-b['test']['accuracy'])*100,
                    test_macro_f1_delta_pp=(a['test']['macro_f1']-b['test']['macro_f1'])*100,
                    same_C=a['C']==b['C'],identical_inputs_and_initialization=True))
        write_csv(root/'historical_baseline_check.csv',historic)
        if historic:
            maximum=max(abs(r['test_accuracy_delta_pp']) for r in historic)
            lines+=['','## Historical baseline replay','',f'Inputs and initialization match saved Random/FPS for every completed baseline. Maximum absolute test Accuracy change: {maximum:.8f} pp (both probe protocols).',
                    'Any nonzero replay difference is reported in historical_baseline_check.csv; historical numbers are not silently substituted.']
    lines+=['','Tuned probe: training-only scaling, validation-selected C. Author probe: raw embedding, C=1.',
            'Coverage uses unweighted undirected graph hops. Selection-order columns mean this is a sampler-plus-order comparison, not a set-only causal test.','']
    (root/'REPORT.md').write_text('\n'.join(lines))
    return actual,expected
