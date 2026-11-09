"""Paired coordinate-supervised recovery with exact original graphs and inputs."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='1'
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import argparse
from concurrent.futures import ProcessPoolExecutor,as_completed
import csv
from datetime import datetime,timezone
import fcntl
import hashlib
import importlib.util
import json
import multiprocessing as mp
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import time
import traceback
from types import SimpleNamespace

HERE=Path(__file__).resolve().parent
REPO=HERE.parents[1]; ROOT=REPO/'task/geoand'
sys.path.insert(0,str(REPO/'task'))
import numpy as np
import scipy
from scipy.sparse.csgraph import shortest_path,connected_components
import torch
from torch_geometric.data import Data
from threadpoolctl import threadpool_limits
from geoand.models.bc_skip import BCSkip
from geoand.runtime.env import seed_everything
from geoand.evaluation.metrics import dG
from geoand.training.features import landmark_features

def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    obj=importlib.util.module_from_spec(spec); spec.loader.exec_module(obj); return obj

study=module('fps_geometry_original_study',ROOT/'experiments/anchor_sensitivity/run.py')
anchor=module('fps_graph_only_core',HERE.parent/'anchor_fps_20261028/core.py')
fast=module('fps_exact_bfs_positions',HERE/'fast_positions.py')
DATASETS=list(study.DATASET_K)
POLICIES=('random','fps')


def write_json(path,value):
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(value,indent=2,allow_nan=False));tmp.replace(path)


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def sources():
    paths=list(HERE.glob('*.py'))+list(HERE.glob('*.cpp'))+[HERE/'PLAN.md',HERE.parent/'anchor_fps_20261028/core.py',ROOT/'experiments/anchor_sensitivity/run.py']
    for pkg in ('models','training','runtime','evaluation','data'):
        paths+=list((ROOT/pkg).rglob('*.py'))
    return sorted(set(paths))


def source_hash():
    h=hashlib.sha256()
    for p in sources():h.update(str(p.relative_to(REPO)).encode());h.update(p.read_bytes())
    return h.hexdigest()


def initial_hash(seed,m):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed);model=BCSkip(m,output_dim=2)
        h=hashlib.sha256()
        for key,value in sorted(model.state_dict().items()):
            h.update(key.encode());h.update(value.numpy().tobytes())
    return h.hexdigest()


def rotation(a,b):
    u,_,vh=np.linalg.svd(a.astype(np.float64).T@b.astype(np.float64),full_matrices=False)
    return u@vh


def numpy_dg(a,b):
    return float(np.square(a.astype(np.float64)@rotation(a,b)-b.astype(np.float64)).sum(1).mean())


def evaluate(x,rec,indices):
    truth=np.asarray(x,dtype=np.float32); pred=np.asarray(rec,dtype=np.float32)
    metrics={part+'_dG':float(dG(torch.from_numpy(truth[idx.numpy()]),torch.from_numpy(pred[idx.numpy()]))) for part,idx in indices.items()}
    fitted=rotation(truth[indices['train'].numpy()],pred[indices['train'].numpy()])
    for part,idx in indices.items():
        metrics[part+'_train_rotation_error']=float(np.square(truth[idx.numpy()].astype(np.float64)@fitted-pred[idx.numpy()].astype(np.float64)).sum(1).mean())
    return metrics


def load_prepared(config,dataset,seed):
    path=Path(config['reference'])/dataset/f'seed{seed}'/'prepared.pt'
    prepared=torch.load(path,map_location='cpu',weights_only=False)
    assert study.array_hash(prepared['x'])==prepared['coordinates_sha256']
    indices=prepared['indices']; n=prepared['n']
    assert study.array_hash(*(indices[k].numpy() for k in ('train','val','test')))==prepared['split_sha256']
    assert torch.unique(torch.cat(list(indices.values()))).numel()==n
    assert len(indices['train'])==int(.6*n) and sum(len(v) for v in indices.values())==n
    for graph in prepared['graphs'].values():
        assert study.array_hash(graph['edge_index'].numpy())==graph['graph_sha256']
    return prepared,dict(path=str(path),sha256=sha(path))


def folder_for(config,dataset,seed,tag):return Path(config['output'])/dataset/f'seed{seed}'/tag


def done(config,folder):
    path=folder/'result.json'
    if not path.exists():return False
    if not config['resume']:raise ValueError('Existing result requires resume')
    result=json.loads(path.read_text());assert result['experiment_id']==config['experiment_id']
    for name,digest in result['artifacts'].items():assert sha(folder/name)==digest
    return True


def prepare_positions(edges,n,m,seed,policy):
    position,hops,info=fast.prepare(edges,n,m,seed,policy)
    if policy=='random':
        old,meta=landmark_features(edges,n,m,seed)
        np.testing.assert_array_equal(old.numpy(),position.numpy())
        np.testing.assert_array_equal(meta['landmark_nodes'],info['landmark_nodes'])
        info['legacy_position_sha256']=meta['position_sha256']
        info['legacy_random_replayed_exact']=True
    return position,hops,info


def independent_gpu_hops(a,ids,device):
    """Independent simultaneous BFS via positive adjacency/frontier products.

    Binary adjacency and nonnegative binary frontiers make >0 an exact
    reachability check, with no floating-point cancellation. This audits CPU
    CSR BFS using a different algorithm and CUDA implementation.
    """
    symmetric=a.maximum(a.T).tocsr()
    matrix=torch.from_numpy((symmetric.toarray()>0).astype(np.float32)).to(device)
    n=a.shape[0];m=len(ids)
    visited=torch.zeros((n,m),dtype=torch.bool,device=device)
    visited[torch.as_tensor(ids,device=device),torch.arange(m,device=device)]=True
    distance=torch.full((n,m),-1,dtype=torch.int32,device=device);distance[visited]=0
    frontier=visited.float()
    depth=0
    while not bool(visited.all()):
        depth+=1
        if depth>=n:raise ValueError('GPU BFS disconnected/invalid graph')
        reached=(matrix@frontier)>0
        new=reached & ~visited
        if not bool(new.any()):raise ValueError('GPU BFS disconnected graph')
        distance[new]=depth;visited|=new;frontier=new.float()
    result=distance.cpu().numpy()
    del matrix,visited,distance,frontier
    return result


def run_partition(config,device,jobs):
    study.initialize_worker(1);torch.cuda.set_device(device)
    failures=[]
    with threadpool_limits(limits=1):
        for dataset,seed in jobs:
            try:
                assert source_hash()==config['source_sha256']
                prepared,provenance=load_prepared(config,dataset,seed)
                group=Path(config['output'])/dataset/f'seed{seed}';group.mkdir(parents=True,exist_ok=True)
                write_json(group/'inputs_reference.json',dict(**provenance,dataset=dataset,seed=seed,nodes=prepared['n'],
                           coordinates_sha256=prepared['coordinates_sha256'],split_sha256=prepared['split_sha256'],
                           split_sizes={k:len(v) for k,v in prepared['indices'].items()}))
                n=prepared['n'];m=min(n,config['landmarks']);init=initial_hash(seed,m)
                for tag,graph in prepared['graphs'].items():
                    root=folder_for(config,dataset,seed,tag);root.mkdir(parents=True,exist_ok=True)
                    a=anchor.adjacency(SimpleNamespace(edge_index=graph['edge_index'],num_nodes=n))
                    components=int(connected_components(a,directed=False,return_labels=False))
                    assert components==graph['components']
                    if components!=1:
                        write_json(root/'unsupported.json',dict(experiment_id=config['experiment_id'],dataset=dataset,seed=seed,graph=tag,
                                   components=components,policies=list(POLICIES),reason='disconnected_graph',graph_sha256=graph['graph_sha256']))
                        print(f'UNSUPPORTED {dataset} seed={seed} {tag} components={components}',flush=True);continue
                    for policy in POLICIES:
                        folder=root/policy;folder.mkdir(exist_ok=True)
                        if done(config,folder):continue
                        if shutil.disk_usage(REPO).free<2*1024**3:raise RuntimeError('Disk reserve below2GiB')
                        print(f'START {dataset} seed={seed} {tag} {policy} device={device}',flush=True)
                        positions,hops,info=prepare_positions(graph['edge_index'],n,m,seed,policy)
                        np.savez_compressed(folder/'positions.npz',positions=positions.numpy(),raw_hops=hops,
                                            anchor_nodes=np.array(info['landmark_nodes']))
                        write_json(folder/'anchors.json',info)
                        rec,state,history,stats=study.fit_geometry(prepared['x'],graph['fields'],graph['edge_index'],positions,
                            prepared['indices'],seed,config['epochs'],device)
                        metrics=evaluate(prepared['x'],rec,prepared['indices'])
                        torch.save(state,folder/'model.pt')
                        np.savez_compressed(folder/'predictions.npz',reconstruction=rec)
                        with (folder/'history.csv').open('w',newline='') as handle:
                            w=csv.writer(handle);w.writerow(['epoch','train_dG']);w.writerows(history)
                        names=('positions.npz','anchors.json','model.pt','predictions.npz','history.csv')
                        result=dict(experiment_id=config['experiment_id'],dataset=dataset,seed=seed,graph=tag,policy=policy,
                                    nodes=n,landmarks=m,output_dimension=2,epochs=config['epochs'],lr=.002,device=device,
                                    initial_weights_sha256=init,graph_sha256=graph['graph_sha256'],
                                    fields_sha256=study.array_hash(graph['fields'].numpy()),coordinates_sha256=prepared['coordinates_sha256'],
                                    split_sha256=prepared['split_sha256'],anchors=info,stats=stats,metrics=metrics,
                                    artifacts={name:sha(folder/name) for name in names})
                        write_json(folder/'result.json',result)
                        print(f"DONE {dataset} seed={seed} {tag} {policy} val_dG={metrics['val_dG']:.7g} test_dG={metrics['test_dG']:.7g} train_seconds={stats['training_seconds']:.1f}",flush=True)
                        del positions,hops,rec,state;torch.cuda.empty_cache()
                del prepared
            except Exception:
                failures.append(dict(dataset=dataset,seed=seed,device=device,traceback=traceback.format_exc()))
                print(failures[-1]['traceback'],flush=True)
    return failures


def write_csv(path,rows):
    if rows:
        with path.open('w',newline='') as handle:
            w=csv.DictWriter(handle,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def summarize(config):
    output=Path(config['output']);results=[];unsupported=[]
    for dataset in config['datasets']:
        for seed in config['seeds']:
            for tag in ('EBALL','KNN'):
                root=folder_for(config,dataset,seed,tag)
                if (root/'unsupported.json').exists():unsupported.append(json.loads((root/'unsupported.json').read_text()))
                for policy in POLICIES:
                    path=root/policy/'result.json'
                    if path.exists():results.append(json.loads(path.read_text()))
    perseed=[];summary=[];paired=[]
    for r in results:
        perseed.append(dict(dataset=r['dataset'],seed=r['seed'],graph=r['graph'],policy=r['policy'],
                            **r['metrics'],parameters=r['stats']['parameters'],max_nearest_hops=r['anchors']['max_nearest_anchor_hops'],
                            mean_nearest_hops=r['anchors']['mean_nearest_anchor_hops'],preprocessing_seconds=r['anchors']['preprocessing_seconds'],
                            training_seconds=r['stats']['training_seconds']))
    metrics=('train_dG','val_dG','test_dG','test_train_rotation_error')
    for dataset in config['datasets']:
        for tag in ('EBALL','KNN'):
            for policy in POLICIES:
                subset=[r for r in perseed if r['dataset']==dataset and r['graph']==tag and r['policy']==policy]
                if not subset:continue
                row=dict(dataset=dataset,graph=tag,policy=policy,n=len(subset))
                for metric in metrics:
                    values=[r[metric] for r in subset];row[metric+'_mean']=float(np.mean(values));row[metric+'_std']=float(np.std(values,ddof=1)) if len(values)>1 else None
                summary.append(row)
            for seed in config['seeds']:
                pair={r['policy']:r for r in perseed if r['dataset']==dataset and r['graph']==tag and r['seed']==seed}
                if len(pair)!=2:continue
                row=dict(dataset=dataset,graph=tag,seed=seed)
                for metric in metrics:
                    row[metric+'_delta']=pair['fps'][metric]-pair['random'][metric]
                    row[metric+'_ratio']=pair['fps'][metric]/max(pair['random'][metric],1e-30)
                paired.append(row)
    write_csv(output/'per_seed.csv',perseed);write_csv(output/'summary.csv',summary);write_csv(output/'paired_deltas.csv',paired)
    nominal=len(config['datasets'])*len(config['seeds'])*4
    write_json(output/'progress.json',dict(completed=len(results),unsupported=len(unsupported)*2,expected=nominal))
    lines=['# GeoAnD流形恢复：Random vs FPS','',f'已保存{len(results)}次训练；明确不支持{len(unsupported)*2}项；名义总数{nominal}。完成须completion.json审计通过。',
           '固定500锚点、2维坐标输出、100轮Adam=.002；只用训练节点坐标的dG损失；约60/10/30 train/val/test。同图、划分、结构字段、初始化，只改变选点。',
           'dG为正交旋转/反射对齐后的平均平方距离，无中心化或尺度拟合；各split独立对齐，越小越好。下面表以×10⁻³显示。','']
    lookup={(r['dataset'],r['graph'],r['policy']):r for r in summary}
    for metric,label in [('val_dG','验证dG'),('test_dG','测试dG'),('test_train_rotation_error','训练节点拟合旋转后的测试误差')]:
        lines += [f'## {label}（×10⁻³）','', '| 数据集 | 图 | n | Random | FPS | FPS/Random均值比 |','|---|---|---:|---:|---:|---:|']
        for dataset in config['datasets']:
            for tag in ('EBALL','KNN'):
                a=lookup.get((dataset,tag,'random'));b=lookup.get((dataset,tag,'fps'))
                if not a or not b:continue
                def fmt(r):
                    std=r[metric+'_std'];return f"{r[metric+'_mean']*1000:.4g} ± {std*1000:.3g}" if std is not None else f"{r[metric+'_mean']*1000:.4g} (n=1)"
                lines.append(f"| {dataset} | {tag} | {a['n']}/{b['n']} | {fmt(a)} | {fmt(b)} | {b[metric+'_mean']/max(a[metric+'_mean'],1e-30):.3f} |")
        lines.append('')
    complete_conditions=[(d,t) for d in config['datasets'] for t in ('EBALL','KNN') if all(lookup.get((d,t,p),{}).get('n')==len(config['seeds']) for p in POLICIES)]
    aggregate={}
    for metric in ('val_dG','test_dG','test_train_rotation_error'):
        ratios=[lookup[d,t,'fps'][metric+'_mean']/max(lookup[d,t,'random'][metric+'_mean'],1e-30) for d,t in complete_conditions]
        if ratios:aggregate[metric]=dict(conditions=len(ratios),fps_better=sum(r<1 for r in ratios),
            geomean_ratio=float(np.exp(np.mean(np.log(ratios)))),median_ratio=float(np.median(ratios)))
    write_json(output/'aggregate.json',aggregate)
    lines += ['## 汇总（仅完整配对条件）','',json.dumps(aggregate,ensure_ascii=False,indent=2),'',
              '固定配置比较，不按测试结果挑选策略；seed同时改变部分图实例/划分/锚点和初始化，组间逐seed共享这些因素。三seed不构成显著性证明。',
              '训练节点拟合旋转的测试误差不会用测试坐标拟合对齐，与历史独立split对齐的dG分别列出。覆盖不是几何误差的充分代理。','',
              '不支持（不得填零或计作失败）：'+json.dumps(unsupported,ensure_ascii=False),'']
    (output/'REPORT.md').write_text('\n'.join(lines))
    return len(results),len(unsupported)*2,nominal


def audit(config):
    checks=[];unsupported=[]
    with threadpool_limits(limits=1):
        for dataset in config['datasets']:
            for seed in config['seeds']:
                prepared,provenance=load_prepared(config,dataset,seed)
                group=Path(config['output'])/dataset/f'seed{seed}'
                saved=json.loads((group/'inputs_reference.json').read_text());assert saved['sha256']==provenance['sha256']
                n=prepared['n'];m=min(n,config['landmarks']);init=initial_hash(seed,m)
                for tag,graph in prepared['graphs'].items():
                    root=folder_for(config,dataset,seed,tag)
                    a=anchor.adjacency(SimpleNamespace(edge_index=graph['edge_index'],num_nodes=n))
                    components=int(connected_components(a,directed=False,return_labels=False))
                    if components!=1:
                        u=json.loads((root/'unsupported.json').read_text());assert u['components']==components
                        unsupported.append(u);continue
                    first=[]
                    for policy in POLICIES:
                        folder=root/policy;r=json.loads((folder/'result.json').read_text())
                        assert r['experiment_id']==config['experiment_id'] and r['initial_weights_sha256']==init
                        assert r['graph_sha256']==graph['graph_sha256'] and r['fields_sha256']==study.array_hash(graph['fields'].numpy())
                        assert r['coordinates_sha256']==prepared['coordinates_sha256'] and r['split_sha256']==prepared['split_sha256']
                        for name,digest in r['artifacts'].items():assert sha(folder/name)==digest
                        with np.load(folder/'positions.npz') as f:
                            ids=f['anchor_nodes'].copy();positions=f['positions'].copy();hops=f['raw_hops'].copy()
                        assert len(ids)==len(set(ids))==m
                        raw=independent_gpu_hops(a,ids,r['device'])
                        np.testing.assert_array_equal(raw,hops)
                        transformed=np.log1p(np.array(raw,dtype=np.float64,order='F'))
                        expected_positions=np.ascontiguousarray((transformed-transformed.mean(0))/(transformed.std(0)+1e-9),dtype=np.float32)
                        np.testing.assert_array_equal(expected_positions,positions)
                        assert hashlib.sha256(positions.tobytes()).hexdigest()==r['anchors']['position_sha256']
                        first.append(int(ids[0]));priority=np.random.RandomState(seed).choice(n,n,replace=False)
                        if policy=='random':
                            np.testing.assert_array_equal(ids,np.random.RandomState(seed).choice(n,m,replace=False))
                            assert r['anchors']['legacy_random_replayed_exact']
                            assert r['anchors']['legacy_position_sha256']==hashlib.sha256(positions.tobytes()).hexdigest()
                        else:
                            assert ids[0]==priority[0];near=np.full(n,np.inf);selected=np.zeros(n,dtype=bool)
                            for col,current in enumerate(ids):
                                near=np.minimum(near,raw[:,col]);selected[current]=True
                                assert float(near.max())==r['anchors']['coverage_radius_history'][col]
                                if col+1<len(ids):
                                    score=near.copy();score[selected]=-1
                                    assert ids[col+1]==priority[np.argmax(score[priority])]
                        device=r['device'];torch.cuda.set_device(device)
                        model=BCSkip(m,output_dim=2).to(device)
                        state=torch.load(folder/'model.pt',map_location='cpu',weights_only=True);model.load_state_dict(state,strict=True);model.eval()
                        data=Data(x=graph['fields'].to(device),edge_index=graph['edge_index'].to(device),positions=torch.from_numpy(positions).to(device))
                        with torch.no_grad():replay=model(data).cpu().numpy()
                        with np.load(folder/'predictions.npz') as f:rec=f['reconstruction'].copy()
                        np.testing.assert_allclose(replay,rec,rtol=1e-4,atol=1e-5)
                        truth=np.asarray(prepared['x'],dtype=np.float32)
                        metrics=evaluate(truth,rec,prepared['indices'])
                        for name,value in metrics.items():np.testing.assert_allclose(value,r['metrics'][name],rtol=1e-5,atol=1e-7)
                        for part,idx in prepared['indices'].items():
                            np.testing.assert_allclose(numpy_dg(truth[idx.numpy()],rec[idx.numpy()]),r['metrics'][part+'_dG'],rtol=1e-4,atol=1e-7)
                        with (folder/'history.csv').open() as f:history=list(csv.DictReader(f))
                        assert len(history)==r['epochs']==config['epochs'] and all(np.isfinite(float(h['train_dG'])) for h in history)
                        assert r['lr']==.002 and r['output_dimension']==2 and r['landmarks']==m
                        assert sum(p.numel() for p in model.parameters())==r['stats']['parameters']
                        checks.append(dict(dataset=dataset,seed=seed,graph=tag,policy=policy,checkpoint_max_abs_error=float(np.abs(replay-rec).max()),passed=True))
                        print(f'AUDIT {dataset} seed={seed} {tag} {policy} OK',flush=True)
                        del model,data,state,replay;torch.cuda.empty_cache()
                    assert first[0]==first[1]
                del prepared
    assert source_hash()==config['source_sha256']
    value=dict(passed=True,checked_fits=len(checks),unsupported_policy_cases=len(unsupported)*2,
               coordinate_graph_fields_splits_verified=True,fps_greedy_and_hops_verified=True,random_legacy_exact=True,
               hops_audit='independent_CUDA_simultaneous_BFS',
               initial_weights_verified=True,checkpoint_replay=True,independent_numpy_dG=True,checks=checks)
    write_json(Path(config['output'])/'audit.json',value);return value


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--reference',type=Path,default=ROOT/'outputs/anchor_count_geometry_20261015')
    p.add_argument('--datasets',nargs='+',choices=DATASETS,default=DATASETS)
    p.add_argument('--seeds',nargs='+',type=int,default=[0,1,2])
    p.add_argument('--gpus',nargs='+',type=int,default=[1,2])
    p.add_argument('--epochs',type=int,default=100)
    p.add_argument('--landmarks',type=int,default=500)
    p.add_argument('--smoke',action='store_true');p.add_argument('--resume',action='store_true');p.add_argument('--detach',action='store_true');p.add_argument('--report-only',action='store_true')
    args=p.parse_args();output=args.output.resolve()
    if args.report_only:print(summarize(json.loads((output/'config.json').read_text())));return
    if not output.is_relative_to(ROOT/'outputs') or output==ROOT/'outputs':p.error('Use dedicated geometry outputs directory')
    if not args.smoke and (args.epochs,args.landmarks)!=(100,500):p.error('Formal fixes100epochs and500anchors')
    for key in ('datasets','seeds','gpus'):
        if not getattr(args,key) or len(set(getattr(args,key)))!=len(getattr(args,key)):p.error('Duplicate/empty '+key)
    output.mkdir(parents=True,exist_ok=True)
    if args.detach:
        stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')
        command=[sys.executable,'-B','-u',str(Path(__file__).resolve())]+[a for a in sys.argv[1:] if a!='--detach']
        logpath=output/f'run_{stamp}.log'
        with logpath.open('x') as log:child=subprocess.Popen(command,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True,env=os.environ.copy())
        write_json(output/f'launch_{stamp}.json',dict(pid=child.pid,log=str(logpath),command=command));print('Detached PID',child.pid,'log:',logpath);return
    with (output/'.run.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        config=vars(args).copy();config.update(output=str(output),reference=str(args.reference.resolve()),source_sha256=source_hash(),protocol='geoand_manifold_fps_random_v2')
        identity={k:v for k,v in config.items() if k not in ('output','resume','detach','report_only')}
        config['experiment_id']=hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()
        manifest=output/'config.json'
        if manifest.exists() and (not args.resume or json.loads(manifest.read_text())['experiment_id']!=config['experiment_id']):p.error('Existing/incompatible output; same config resume required')
        write_json(manifest,config)
        for source in sources():
            dest=output/'source'/source.relative_to(REPO);dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(source,dest)
        write_json(output/'environment.json',dict(python=platform.python_version(),torch=torch.__version__,numpy=np.__version__,scipy=scipy.__version__,
                   gpu={g:torch.cuda.get_device_name(g) for g in args.gpus},threads=1,cublas_workspace=os.environ['CUBLAS_WORKSPACE_CONFIG']))
        jobs=[(d,s) for d in args.datasets for s in args.seeds]
        assignments=[dict(device=f'cuda:{g}',jobs=jobs[i::len(args.gpus)]) for i,g in enumerate(args.gpus)]
        write_json(output/'assignments.json',assignments);failures=[]
        with ProcessPoolExecutor(max_workers=len(args.gpus),mp_context=mp.get_context('spawn')) as pool:
            futures=[pool.submit(run_partition,config,a['device'],a['jobs']) for a in assignments if a['jobs']]
            for f in as_completed(futures):
                try:failures.extend(f.result())
                except Exception:failures.append(dict(traceback=traceback.format_exc()))
                write_json(output/'failures.json',failures);summarize(config)
        completed,unsupported,expected=summarize(config);passed=False
        if not failures and completed+unsupported==expected:
            try:study.initialize_worker(1);audit(config);passed=True
            except Exception:failures.append(dict(stage='audit',traceback=traceback.format_exc()))
        write_json(output/'failures.json',failures)
        write_json(output/'completion.json',dict(completed=completed,unsupported=unsupported,expected=expected,failure_count=len(failures),audit_passed=passed,
                   smoke=args.smoke,finished_utc=datetime.now(timezone.utc).isoformat()))
        if failures or completed+unsupported!=expected:raise SystemExit('Incomplete; see failures.json')
        print(f'Completed and audited {completed} valid + {unsupported} unsupported / {expected}',flush=True)


if __name__=='__main__':main()
