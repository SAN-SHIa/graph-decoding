"""Append floor(log2(N))**2 singleton-anchor budgets to a completed geometry study."""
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

POLICY = 'log2sq'


def anchor_count(n):
    if not isinstance(n, int) or n < 2:
        raise ValueError('Need integer N >= 2')
    return min(n, (n.bit_length()-1)**2)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verify_reference(reference):
    config = json.loads((reference/'config.json').read_text())
    status = json.loads((reference/'status.json').read_text())
    if status['status'] != 'complete':
        raise ValueError('Reference batch is incomplete')
    if config['epochs'] != 100 or config['lr'] != .002 or config['seeds'] != [0,1,2]:
        raise ValueError('Reference training protocol mismatch')
    # Verify all original source files remain unchanged. Added extension files are separate.
    snapshot = reference/'source'
    for old in snapshot.rglob('*'):
        if old.is_file():
            current = study.ROOT/old.relative_to(snapshot)
            if not current.is_file() or sha(current) != sha(old):
                raise ValueError(f'Original source differs: {current}')
    return config


def run_group(config, dataset, seed):
    with threadpool_limits(limits=config['threads']):
        if study.digest_sources() != config['source_sha256']:
            raise ValueError('Source changed after launch')
        device = config['device']
        if device.startswith('cuda'):
            torch.cuda.set_device(device)
        reference = Path(config['reference'])/dataset/f'seed{seed}'
        group = Path(config['output'])/dataset/f'seed{seed}'
        group.mkdir(parents=True, exist_ok=True)
        prepared = torch.load(reference/'prepared.pt', map_location='cpu', weights_only=False)
        assert prepared['experiment_id'] == config['reference_experiment_id']
        n, indices = prepared['n'], prepared['indices']
        m = anchor_count(n)
        assert study.array_hash(prepared['x']) == prepared['coordinates_sha256']
        assert study.array_hash(*(indices[k].numpy() for k in ('train','val','test'))) == prepared['split_sha256']
        study.write_json(group/'dataset.json', dict(dataset=dataset, seed=seed, nodes=n, anchors=m,
            reference=str(reference), split_sha256=prepared['split_sha256'],
            split_sizes={k:len(v) for k,v in indices.items()}))
        for tag, graph in prepared['graphs'].items():
            dest = group/tag
            dest.mkdir(exist_ok=True)
            if graph['components'] != 1:
                study.write_json(dest/'unsupported.json', dict(dataset=dataset,seed=seed,graph=tag,
                    policy=POLICY,components=graph['components'],reason='disconnected_graph'))
                print(f'UNSUPPORTED {dataset} seed={seed} {tag}', flush=True)
                continue
            path = dest/'result.json'
            if path.exists():
                assert json.loads(path.read_text())['experiment_id'] == config['experiment_id']
                continue
            metadata = json.loads((reference/tag/'anchors.json').read_text())
            whole = torch.load(reference/tag/'positions.pt',map_location='cpu',weights_only=True)
            assert hashlib.sha256(whole.numpy().tobytes()).hexdigest() == metadata['position_sha256']
            selected = np.random.RandomState(seed).choice(n,m,replace=False)
            np.testing.assert_array_equal(selected,metadata['landmark_nodes'][:m])
            positions = whole[:,:m].contiguous()
            del whole
            assert study.array_hash(graph['edge_index'].numpy()) == graph['graph_sha256']
            print(f'START {dataset} seed={seed} {tag} log2sq={m}',flush=True)
            rec,state,history,stats = study.fit_geometry(prepared['x'],graph['fields'],graph['edge_index'],
                positions,indices,seed,config['epochs'],device)
            torch.save(state,dest/'model.pt')
            np.savez_compressed(dest/'predictions.npz',reconstruction=rec,anchor_nodes=selected)
            with (dest/'history.csv').open('w',newline='') as handle:
                writer=csv.writer(handle)
                writer.writerow(['epoch','train_dG'])
                writer.writerows(history)
            study.write_json(path,dict(experiment_id=config['experiment_id'],reference_experiment_id=config['reference_experiment_id'],
                dataset=dataset,seed=seed,graph=tag,policy=POLICY,anchors=m,nodes=n,epochs=config['epochs'],
                graph_sha256=graph['graph_sha256'],split_sha256=prepared['split_sha256'],
                coordinates_sha256=prepared['coordinates_sha256'],positions_sha256=study.array_hash(positions.numpy()),
                anchor_nodes=selected.tolist(),**stats))
            print(f"DONE {dataset} seed={seed} {tag} m={m} val_dG={stats['val_dG']:.8g} seconds={stats['training_seconds']:.1f}",flush=True)
            if device.startswith('cuda'):
                torch.cuda.empty_cache()
        return dict(dataset=dataset,seed=seed,completed=True)


def summarize(config):
    output,reference = Path(config['output']),Path(config['reference'])
    assert sha(reference/'validation_summary.csv') == config['reference_summary_sha256']
    with (reference/'validation_summary.csv').open() as handle:
        old=list(csv.DictReader(handle))
    for r in old:
        for k in ('anchors','parameters'):
            r[k]=int(r[k])
        for k in ('val_dG_mean','val_dG_std','training_seconds'):
            r[k]=float(r[k])
        r.update(source_batch=str(reference),reused=True)
    new,all_runs,unsupported=[],[],[]
    for dataset in config['datasets']:
        prepared_by_seed={s:torch.load(reference/dataset/f'seed{s}'/'prepared.pt',map_location='cpu',weights_only=False) for s in config['seeds']}
        for tag in ('EBALL','KNN'):
            excluded=[s for s in config['seeds'] if (output/dataset/f'seed{s}'/tag/'unsupported.json').exists()]
            if excluded:
                assert len(excluded)==len(config['seeds'])
                unsupported.append(dict(dataset=dataset,graph=tag,seeds=excluded))
                continue
            batch=[]
            for seed in config['seeds']:
                folder=output/dataset/f'seed{seed}'/tag
                r=json.loads((folder/'result.json').read_text())
                prepared=prepared_by_seed[seed]
                assert r['experiment_id']==config['experiment_id'] and r['anchors']==anchor_count(prepared['n'])
                assert r['graph_sha256']==prepared['graphs'][tag]['graph_sha256']
                assert r['split_sha256']==prepared['split_sha256']
                with np.load(folder/'predictions.npz') as saved:
                    rec=torch.from_numpy(saved['reconstruction'].copy())
                    np.testing.assert_array_equal(saved['anchor_nodes'],r['anchor_nodes'])
                assert rec.shape==(r['nodes'],2) and torch.isfinite(rec).all()
                truth=torch.as_tensor(prepared['x'],dtype=torch.float32)
                for part in ('train','val'):
                    idx=prepared['indices'][part]
                    np.testing.assert_allclose(float(study.dG(truth[idx],rec[idx])),r[part+'_dG'],rtol=1e-5,atol=1e-7)
                batch.append(r)
            all_runs.extend(batch)
            values=[r['val_dG'] for r in batch]
            new.append(dict(dataset=dataset,graph=tag,policy=POLICY,anchors=batch[0]['anchors'],
                val_dG_mean=float(np.mean(values)),val_dG_std=float(np.std(values,ddof=1)),
                training_seconds=float(np.mean([r['training_seconds'] for r in batch])),parameters=batch[0]['parameters'],
                source_batch=str(output),reused=False))
    assert {(r['dataset'],r['graph']) for r in new} == {(r['dataset'],r['graph']) for r in old}
    for filename,values in (('validation_summary.csv',new),('combined_validation_summary.csv',old+new),
                            ('all_runs.csv',[{k:v for k,v in r.items() if k!='anchor_nodes'} for r in all_runs])):
        with (output/filename).open('w',newline='') as handle:
            writer=csv.DictWriter(handle,fieldnames=list(values[0]))
            writer.writeheader()
            writer.writerows(values)
    rows=old+new
    policies=config['reference_policies']+[POLICY]
    baseline={(r['dataset'],r['graph']):r['val_dG_mean'] for r in old if r['policy']=='500'}
    ranking=[]
    for policy in policies:
        subset=[r for r in rows if r['policy']==policy]
        ratios=[max(r['val_dG_mean'],1e-12)/max(baseline[(r['dataset'],r['graph'])],1e-12) for r in subset]
        ranking.append(dict(policy=policy,relative_validation_geomean=float(np.exp(np.mean(np.log(ratios)))),
                            mean_anchors=float(np.mean([r['anchors'] for r in subset]))))
    best=min(r['relative_validation_geomean'] for r in ranking)
    chosen=min((r for r in ranking if r['relative_validation_geomean']<=1.05*best),key=lambda r:(r['mean_anchors'],r['relative_validation_geomean']))
    study.write_json(output/'selection.json',dict(selected=chosen,ranking=ranking,uses_test=False,relative_tolerance=.05))
    lines=['# GeoAnD anchor 数量补充实验：floor(log2(N))²','',
        f'新增 {len(all_runs)} 次训练；复用原批次 420 次结果。原图、划分、seed、模型与 100 轮训练协议相同。',
        '新增规则仍使用单节点随机 anchor，不是 P-GNN 多尺度集合。N=5000/4900 时 m=144；N=2490 时 m=121。','',
        '| 数量规则 | 相对 500 的验证 dG（几何平均，越低越好） | 平均实际 anchor 数量 |','|---|---:|---:|']
    for r in ranking:
        lines.append(f"| {r['policy']} | {r['relative_validation_geomean']:.4f} | {r['mean_anchors']:.1f} |")
    lines+=['',f"按原预声明验证规则选中：**{chosen['policy']}**。5% 容差不是统计显著性判据。",'',
        '下表为 3 个 seed 的验证 dG 均值 ± 样本标准差。','',
        '| 数据集 | 图 | '+' | '.join(policies)+' |','|---|---|'+'---:|'*len(policies)]
    for dataset,tag in baseline:
        subset={r['policy']:r for r in rows if r['dataset']==dataset and r['graph']==tag}
        cells=[f"{subset[p]['val_dG_mean']:.5g} ± {subset[p]['val_dG_std']:.2g}" for p in policies]
        lines.append(f'| {dataset} | {tag} | '+' | '.join(cells)+' |')
    lines+=['','不连通条件：'+json.dumps(unsupported),'',
        '仅使用验证指标比较数量，本补充报告不读取测试集评分。改变数量也改变投影层容量与初始化随机流；此实验不等价于 P-GNN 对比。',
        '复用图和特征的成本未计入新增训练时间；共享 GPU 时间不可作严格效率对比。']
    (output/'REPORT.md').write_text('\n'.join(lines)+'\n')
    study.write_json(output/'status.json',dict(status='complete',completed_fits=len(all_runs),unsupported_fits=6,
        failures=0,selected=chosen))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--device',default='cuda:2')
    parser.add_argument('--workers',type=int,default=3)
    parser.add_argument('--threads',type=int,default=4)
    parser.add_argument('--resume',action='store_true')
    args=parser.parse_args()
    reference,output=args.reference.resolve(),args.output.resolve()
    if min(args.workers,args.threads)<1 or not output.is_relative_to(study.ROOT/'outputs') or output==reference or output==study.ROOT/'outputs':
        parser.error('Need positive workers/threads and separate geoand/outputs directory')
    ref=verify_reference(reference)
    output.mkdir(parents=True,exist_ok=True)
    with (output/'.run.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        config=dict(reference=str(reference),output=str(output),reference_experiment_id=ref['experiment_id'],
            reference_summary_sha256=sha(reference/'validation_summary.csv'),reference_policies=ref['policies'],
            datasets=ref['datasets'],seeds=ref['seeds'],epochs=ref['epochs'],lr=ref['lr'],policy=POLICY,
            formula='min(N, floor(log2(N))**2)',device=args.device,workers=args.workers,threads=args.threads,
            source_sha256=study.digest_sources())
        identity={k:v for k,v in config.items() if k not in ('output','workers')}
        config['experiment_id']=hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()
        manifest=output/'config.json'
        if manifest.exists() and (not args.resume or json.loads(manifest.read_text())['experiment_id']!=config['experiment_id']):
            parser.error('Existing output requires --resume and matching identity')
        study.write_json(manifest,config)
        for path in study.source_files():
            dest=output/'source'/path.relative_to(study.ROOT)
            dest.parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(path,dest)
        study.write_json(output/'environment.json',dict(python=sys.version,numpy=np.__version__,torch=torch.__version__,
            device=args.device,pid=os.getpid(),started_utc=datetime.now(timezone.utc).isoformat()))
        study.write_json(output/'status.json',dict(status='running',requested_fits=66))
        failures=[]
        with ProcessPoolExecutor(max_workers=args.workers,mp_context=mp.get_context('spawn'),
                                 initializer=study.initialize_worker,initargs=(args.threads,)) as pool:
            futures={pool.submit(run_group,config,d,s):(d,s) for d in config['datasets'] for s in config['seeds']}
            for future in as_completed(futures):
                try:
                    print(future.result(),flush=True)
                except Exception:
                    failure=dict(job=futures[future],traceback=traceback.format_exc())
                    failures.append(failure)
                    print(failure,flush=True)
                study.write_json(output/'progress.json',dict(completed_fits=len(list(output.glob('*/*/*/result.json'))),
                    unsupported_fits=len(list(output.glob('*/*/*/unsupported.json'))),failures=len(failures)))
        if failures:
            study.write_json(output/'status.json',dict(status='failed',failures=failures))
            raise SystemExit(1)
        try:
            summarize(config)
        except Exception:
            study.write_json(output/'status.json',dict(status='failed',phase='summary_or_audit',traceback=traceback.format_exc()))
            raise


if __name__=='__main__':
    main()
