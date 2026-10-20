"""Fresh square-root/power-law geometry runs on the original cached graph/splits."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import shutil
import sys
import traceback

import numpy as np
import torch
from threadpoolctl import threadpool_limits
import run as study
from extend_log2sq import verify_reference

RULES_DIR = study.ROOT.parent/'downstream_task/anchor_ratio'
# Keep this experiment's run.py ahead of downstream's identically named runner,
# including when multiprocessing spawn reconstructs the interpreter path.
sys.path.append(str(RULES_DIR))
from budget_rules import SQRT_POWER_POLICIES, LABELS, count_for


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run_group(config,dataset,seed):
    with threadpool_limits(limits=config['threads']):
        assert study.digest_sources()==config['source_sha256']
        assert sha(RULES_DIR/'budget_rules.py')==config['budget_rules_sha256']
        device=config['device']
        torch.cuda.set_device(device)
        reference=Path(config['reference'])/dataset/f'seed{seed}'
        group=Path(config['output'])/dataset/f'seed{seed}'
        group.mkdir(parents=True,exist_ok=True)
        prepared=torch.load(reference/'prepared.pt',map_location='cpu',weights_only=False)
        assert prepared['experiment_id']==config['reference_experiment_id']
        n,indices=prepared['n'],prepared['indices']
        assert study.array_hash(prepared['x'])==prepared['coordinates_sha256']
        assert study.array_hash(*(indices[k].numpy() for k in ('train','val','test')))==prepared['split_sha256']
        study.write_json(group/'dataset.json',dict(dataset=dataset,seed=seed,nodes=n,reference=str(reference),
            prepared_sha256=sha(reference/'prepared.pt'),split_sha256=prepared['split_sha256'],
            split_sizes={k:len(v) for k,v in indices.items()}))
        for tag,graph in prepared['graphs'].items():
            folder=group/tag;folder.mkdir(exist_ok=True)
            assert study.array_hash(graph['edge_index'].numpy())==graph['graph_sha256']
            if graph['components']!=1:
                study.write_json(folder/'unsupported.json',dict(dataset=dataset,seed=seed,graph=tag,
                    components=graph['components'],reason='disconnected_graph',policies=config['policies']))
                print(f'UNSUPPORTED {dataset} seed={seed} {tag}',flush=True)
                continue
            maximum=max(count_for(p,n) for p in config['policies'])
            cache=folder/'positions.pt'
            if cache.exists():
                positions=torch.load(cache,map_location='cpu',weights_only=True)
                metadata=json.loads((folder/'anchors.json').read_text())
            else:
                print(f'PREPROCESS {dataset} seed={seed} {tag} anchors={maximum}',flush=True)
                positions,metadata=study.landmark_features(graph['edge_index'],n,maximum,seed)
                study.write_json(folder/'anchors.json',metadata)
                torch.save(positions,cache.with_suffix('.tmp'));cache.with_suffix('.tmp').replace(cache)
            assert positions.shape==(n,maximum)
            assert hashlib.sha256(positions.numpy().tobytes()).hexdigest()==metadata['position_sha256']
            old=torch.load(reference/tag/'positions.pt',map_location='cpu',weights_only=True)
            old_meta=json.loads((reference/tag/'anchors.json').read_text())
            shared=min(old.shape[1],maximum)
            np.testing.assert_array_equal(positions[:,:shared].numpy(),old[:,:shared].numpy())
            np.testing.assert_array_equal(metadata['landmark_nodes'][:shared],old_meta['landmark_nodes'][:shared])
            del old
            study.write_json(folder/'prefix_audit.json',dict(passed=True,checked_columns=shared,
                original_positions=str(reference/tag/'positions.pt'),original_position_sha256=old_meta['position_sha256']))
            for policy in config['policies']:
                dest=folder/policy;dest.mkdir(exist_ok=True)
                if (dest/'result.json').exists():
                    assert json.loads((dest/'result.json').read_text())['experiment_id']==config['experiment_id']
                    continue
                m=count_for(policy,n)
                selected=np.random.RandomState(seed).choice(n,m,replace=False)
                np.testing.assert_array_equal(selected,metadata['landmark_nodes'][:m])
                features=positions[:,:m].contiguous()
                print(f'START {dataset} seed={seed} {tag} policy={policy} anchors={m}',flush=True)
                rec,state,history,stats=study.fit_geometry(prepared['x'],graph['fields'],graph['edge_index'],
                    features,indices,seed,config['epochs'],device)
                torch.save(state,dest/'model.pt')
                np.savez_compressed(dest/'predictions.npz',reconstruction=rec,anchor_nodes=selected)
                with (dest/'history.csv').open('w',newline='') as handle:
                    writer=csv.writer(handle);writer.writerow(['epoch','train_dG']);writer.writerows(history)
                study.write_json(dest/'result.json',dict(experiment_id=config['experiment_id'],
                    reference_experiment_id=config['reference_experiment_id'],dataset=dataset,seed=seed,graph=tag,
                    policy=policy,anchors=m,nodes=n,epochs=config['epochs'],device=device,worker_pid=os.getpid(),
                    graph_sha256=graph['graph_sha256'],split_sha256=prepared['split_sha256'],
                    coordinates_sha256=prepared['coordinates_sha256'],positions_sha256=study.array_hash(features.numpy()),
                    anchor_nodes=selected.tolist(),**stats))
                print(f"DONE {dataset} seed={seed} {tag} policy={policy} val_dG={stats['val_dG']:.8g} seconds={stats['training_seconds']:.1f}",flush=True)
                torch.cuda.empty_cache()
        return dict(dataset=dataset,seed=seed,completed=True)


def summarize(config):
    output=Path(config['output']);reference=Path(config['reference'])
    summaries,runs,unsupported=[],[],[]
    for dataset in config['datasets']:
        prepared={s:torch.load(reference/dataset/f'seed{s}'/'prepared.pt',map_location='cpu',weights_only=False) for s in config['seeds']}
        for tag in ('EBALL','KNN'):
            excluded=[s for s in config['seeds'] if (output/dataset/f'seed{s}'/tag/'unsupported.json').exists()]
            if excluded:
                assert len(excluded)==len(config['seeds'])
                unsupported.append(dict(dataset=dataset,graph=tag,seeds=excluded));continue
            for policy in config['policies']:
                batch=[]
                for seed in config['seeds']:
                    folder=output/dataset/f'seed{seed}'/tag/policy
                    r=json.loads((folder/'result.json').read_text());p=prepared[seed]
                    assert r['experiment_id']==config['experiment_id'] and r['epochs']==config['epochs']
                    assert r['graph_sha256']==p['graphs'][tag]['graph_sha256'] and r['split_sha256']==p['split_sha256']
                    m=count_for(policy,p['n']);assert r['anchors']==m
                    with np.load(folder/'predictions.npz') as saved:
                        rec=torch.from_numpy(saved['reconstruction'].copy())
                        np.testing.assert_array_equal(saved['anchor_nodes'],np.random.RandomState(seed).choice(p['n'],m,replace=False))
                    assert rec.shape==(p['n'],2) and torch.isfinite(rec).all()
                    truth=torch.as_tensor(p['x'],dtype=torch.float32)
                    for part in ('train','val'):
                        idx=p['indices'][part]
                        np.testing.assert_allclose(float(study.dG(truth[idx],rec[idx])),r[part+'_dG'],rtol=1e-5,atol=1e-7)
                    state=torch.load(folder/'model.pt',map_location='cpu',weights_only=True)
                    assert state['position_projection.0.weight'].shape==(32,m)
                    with (folder/'history.csv').open() as h:assert len(list(csv.DictReader(h)))==config['epochs']
                    features=torch.load(folder.parent/'positions.pt',map_location='cpu',weights_only=True)[:,:m].contiguous()
                    assert study.array_hash(features.numpy())==r['positions_sha256']
                    batch.append(r)
                runs+=batch
                summaries.append(dict(dataset=dataset,graph=tag,policy=policy,anchors=batch[0]['anchors'],nodes=batch[0]['nodes'],
                    val_dG_mean=float(np.mean([r['val_dG'] for r in batch])),
                    val_dG_std=float(np.std([r['val_dG'] for r in batch],ddof=1)) if len(batch)>1 else 0.,
                    training_seconds=float(np.mean([r['training_seconds'] for r in batch])),parameters=batch[0]['parameters'],
                    source_batch=str(output),reused=False))
    conditions={(r['dataset'],r['graph']) for r in summaries}
    base={c:float(np.exp(np.mean([np.log(r['val_dG_mean']) for r in summaries if (r['dataset'],r['graph'])==c]))) for c in conditions}
    ranking=[]
    for policy in config['policies']:
        rr=[r for r in summaries if r['policy']==policy]
        ranking.append(dict(policy=policy,label=LABELS[policy],mean_anchors=float(np.mean([r['anchors'] for r in rr])),
            relative_validation_geomean=float(np.exp(np.mean([np.log(r['val_dG_mean']/base[(r['dataset'],r['graph'])]) for r in rr])))))
    best=min(ranking,key=lambda r:r['relative_validation_geomean'])
    eligible=[r for r in ranking if r['relative_validation_geomean']<=best['relative_validation_geomean']*1.05]
    choice=min(eligible,key=lambda r:(r['mean_anchors'],r['relative_validation_geomean']))
    study.write_json(output/'selection.json',dict(uses_test=False,normalization='within-condition geometric mean across all thirteen rules',
        best_validation=best,smallest_budget_within_5pct=choice,relative_tolerance=.05,ranking=ranking))
    for name,rows in [('validation_summary.csv',summaries),('all_runs.csv',[{k:v for k,v in r.items() if k!='anchor_nodes'} for r in runs])]:
        with (output/name).open('w',newline='') as h:
            w=csv.DictWriter(h,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    study.write_json(output/'fresh_audit.json',dict(passed=True,checked_fits=len(runs),graph_split_identity=True,
        anchor_identity=True,positions_hash=True,projection_shapes=True,epochs_checked=True,replayed_train_val_dG=True))
    lines=['# 几何恢复：平方根与幂律锚点数量实验','',
        f"完成 {len(runs)} 次新训练；每次 {config['epochs']} epochs；seed {config['seeds']}。",
        '所有规则均为均匀无放回随机单节点锚点，数量向上取整并截断到 N。未使用固定数量规则。',
        '图与约 60/10/30 的训练/验证/测试划分复用并核验原批次；无验证或测试坐标参与训练。',
        '归一化参照是每个条件全部十三种规则的验证误差几何均值；聚合后越低越好。','',
        '| 规则 | 平均实际数量 | 归一化验证 dG |','|---|---:|---:|']
    for r in sorted(ranking,key=lambda r:r['mean_anchors']):
        lines.append(f"| {r['label']} | {r['mean_anchors']:.2f} | {r['relative_validation_geomean']:.6f} |")
    lines+=['','不支持的图条件：'+json.dumps(unsupported,ensure_ascii=False),
        '数量同时改变参数量和后续初始化随机流。三个 seed 不足以宣称显著性；均值前沿不指定普遍最优数量。',
        '复用最大数量距离缓存，耗时不宜作为独立端到端成本比较。']
    (output/'REPORT.md').write_text('\n'.join(lines)+'\n')
    study.write_json(output/'status.json',dict(status='smoke_complete' if config['smoke'] else 'complete',
        fresh_fits=len(runs),unsupported_fits=len(unsupported)*len(config['seeds'])*len(config['policies']),failures=0))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference',type=Path,default=study.ROOT/'outputs/anchor_count_geometry_20261015')
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--policies',nargs='+',choices=SQRT_POWER_POLICIES,default=list(SQRT_POWER_POLICIES))
    parser.add_argument('--datasets',nargs='+',choices=list(study.DATASET_K))
    parser.add_argument('--seeds',nargs='+',type=int,default=[0,1,2])
    parser.add_argument('--epochs',type=int,default=100)
    parser.add_argument('--device',default='cuda:3')
    parser.add_argument('--workers',type=int,default=6)
    parser.add_argument('--threads',type=int,default=1)
    parser.add_argument('--resume',action='store_true')
    parser.add_argument('--smoke',action='store_true')
    args=parser.parse_args();ref=verify_reference(args.reference.resolve())
    if not args.smoke and (args.epochs!=100 or args.seeds!=[0,1,2] or args.policies!=list(SQRT_POWER_POLICIES)):
        parser.error('Formal runs require the thirteen declared rules, seeds 0/1/2 and 100 epochs')
    output=args.output.resolve()
    if not output.is_relative_to(study.ROOT/'outputs') or output==study.ROOT/'outputs' or output==args.reference.resolve():
        parser.error('Use a dedicated geometry outputs directory')
    for v in [args.epochs,args.workers,args.threads]:assert v>0
    output.mkdir(parents=True,exist_ok=True)
    with (output/'.run.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        config=dict(reference=str(args.reference.resolve()),output=str(output),reference_experiment_id=ref['experiment_id'],
            datasets=args.datasets or ref['datasets'],seeds=args.seeds,policies=args.policies,epochs=args.epochs,lr=.002,
            device=args.device,workers=args.workers,threads=args.threads,smoke=args.smoke,
            source_sha256=study.digest_sources(),budget_rules_sha256=sha(RULES_DIR/'budget_rules.py'))
        identity={k:v for k,v in config.items() if k not in ('output','workers')}
        config['experiment_id']=hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()
        manifest=output/'config.json'
        if manifest.exists() and (not args.resume or json.loads(manifest.read_text())['experiment_id']!=config['experiment_id']):
            parser.error('Existing output requires --resume and matching experiment identity')
        study.write_json(manifest,config)
        for p in study.source_files():
            dest=output/'source'/p.relative_to(study.ROOT);dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,dest)
        shutil.copy2(RULES_DIR/'budget_rules.py',output/'source/shared_budget_rules.py')
        study.write_json(output/'environment.json',dict(python=sys.version,numpy=np.__version__,torch=torch.__version__,
            device=args.device,pid=os.getpid(),started_utc=datetime.now(timezone.utc).isoformat()))
        study.write_json(output/'status.json',dict(status='running',requested_fits=2*len(config['datasets'])*len(config['seeds'])*len(config['policies'])))
        failures=[]
        with ProcessPoolExecutor(max_workers=args.workers,mp_context=mp.get_context('spawn'),initializer=study.initialize_worker,
                                 initargs=(args.threads,)) as pool:
            futures={pool.submit(run_group,config,d,s):(d,s) for d in config['datasets'] for s in config['seeds']}
            for future in as_completed(futures):
                try:print(future.result(),flush=True)
                except Exception:
                    failure=dict(job=futures[future],traceback=traceback.format_exc());failures.append(failure);print(failure,flush=True)
                study.write_json(output/'progress.json',dict(completed_fits=len(list(output.glob('*/*/*/*/result.json'))),
                    unsupported_fits=len(list(output.glob('*/*/*/unsupported.json')))*len(config['policies']),failures=len(failures)))
        if failures:
            study.write_json(output/'status.json',dict(status='failed',failures=failures));raise SystemExit(1)
        torch.set_num_threads(1)
        try:
            with threadpool_limits(limits=1):summarize(config)
        except Exception:
            study.write_json(output/'status.json',dict(status='failed',phase='audit_or_summary',traceback=traceback.format_exc()));raise


if __name__=='__main__':
    main()
