"""Fresh paired FPS/random GeoAnD experiments using unchanged shared trainers."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='1'
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')

import argparse
from concurrent.futures import ProcessPoolExecutor,as_completed
from datetime import datetime,timezone
import csv
import fcntl
import hashlib
import json
import multiprocessing as mp
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import time
import traceback

HERE=Path(__file__).resolve().parent
REPO=HERE.parents[1]
ROOT=REPO/'task/downstream_task'
sys.path.insert(0,str(ROOT))
import numpy as np
import scipy
from scipy.sparse.csgraph import shortest_path
import sklearn
import torch
from threadpoolctl import threadpool_limits
from data import load_graph
from edge_bce_tuning.core import fit,make_encoder
from models.improvements import landmark_positions,five_fields
from runtime.integrity import initialize_worker,write_json
from evaluation.probes import linear_probes
from sampling import prepare,adjacency,positions_from_hops,midpoint

POLICIES=('random','fps','midpoint')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def array_sha(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def sources():
    paths=list(HERE.glob('*.py'))+[HERE/'PLAN.md',ROOT/'edge_bce_tuning/core.py', HERE.parent/'anchor_fps_20261028/core.py', HERE.parent/'anchor_midpoint_fps_20261110/core.py', HERE.parent/'anchor_midpoint_fps_20261110/exact_bfs.cpp']
    for pkg in ('data','models','training','evaluation','runtime'):
        paths.extend((ROOT/pkg).rglob('*.py'))
    return sorted(set(paths))


def source_hash():
    h=hashlib.sha256()
    for p in sources():
        h.update(str(p.relative_to(REPO)).encode()); h.update(p.read_bytes())
    return h.hexdigest()


def state_hash(state):
    h=hashlib.sha256()
    for name,tensor in sorted(state.items()):
        h.update(name.encode()); h.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def group_folder(config,dataset,seed):
    return Path(config['output'])/dataset/f'seed{seed}'


def reference_check(dataset,seed,meta,y,masks):
    folder=ROOT/'outputs/pgnn_bce400_20260920'/dataset/f'seed{seed}'
    previous=json.loads((folder/'dataset.json').read_text())
    if previous['graph_sha256']!=meta['graph_sha256']:
        raise ValueError('Historical graph mismatch')
    with np.load(folder/'evaluation_split.npz') as saved:
        np.testing.assert_array_equal(saved['labels'],y.numpy())
        for k,v in masks.items(): np.testing.assert_array_equal(saved[k],v.numpy())
    return dict(dataset_metadata=str(folder/'dataset.json'),dataset_metadata_sha256=sha(folder/'dataset.json'),
                split=str(folder/'evaluation_split.npz'),split_sha256=sha(folder/'evaluation_split.npz'))


def is_done(config,folder):
    path=folder/'result.json'
    if not path.exists(): return False
    if not config['resume']: raise ValueError('Existing result without --resume')
    result=json.loads(path.read_text())
    if result['experiment_id']!=config['experiment_id']: raise ValueError('Experiment identity mismatch')
    for name,digest in result['artifacts'].items():
        if sha(folder/name)!=digest: raise ValueError('Resume artifact changed: '+name)
    return True


def run_partition(config,device,jobs):
    initialize_worker(1)
    torch.cuda.set_device(device)
    failures=[]
    with threadpool_limits(limits=1):
        for dataset,seed in jobs:
            try:
                if source_hash()!=config['source_sha256']: raise ValueError('Sources changed during experiment')
                graph,y,masks,meta=load_graph(dataset,0)
                provenance=reference_check(dataset,seed,meta,y,masks)
                group=group_folder(config,dataset,seed); group.mkdir(parents=True,exist_ok=True)
                write_json(group/'dataset.json',meta)
                write_json(group/'reference_identity.json',provenance)
                fields=five_fields(graph,logarithmic=True).numpy()
                np.savez_compressed(group/'shared_inputs.npz',five_fields=fields,edge_index=graph.edge_index.numpy())
                np.savez_compressed(group/'evaluation_split.npz',labels=y.numpy(),**{k:v.numpy() for k,v in masks.items()})
                initial_hashes=[]
                for policy in POLICIES:
                    folder=group/policy; folder.mkdir(exist_ok=True)
                    if is_done(config,folder):
                        initial_hashes.append(json.loads((folder/'result.json').read_text())['initial_weights_sha256'])
                        continue
                    print(f'START {dataset} seed={seed} {policy} device={device}',flush=True)
                    p,hops,info=prepare(graph,seed,min(config['landmarks'],graph.num_nodes),policy)
                    if policy=='random':
                        expected,pmeta=landmark_positions(graph,seed,p.shape[1])
                        np.testing.assert_array_equal(p.numpy(),expected.numpy())
                        assert info['landmark_nodes']==pmeta['landmark_nodes']
                    if not config['smoke'] and policy in ('random','fps'):
                        old_path=ROOT/'outputs/anchor_fps_20261028'/dataset/f'seed{seed}'/policy/'result.json'
                        historical=json.loads(old_path.read_text())
                        for key in ('position_sha256','raw_hops_sha256','landmark_nodes'):
                            assert info[key]==historical['anchors'][key], ('Historical input mismatch',key)
                    write_json(folder/'anchors.json',info)
                    np.savez_compressed(folder/'positions.npz',positions=p.numpy(),raw_hops=hops,
                                        landmark_nodes=np.array(info['landmark_nodes']))
                    # Independent construction is forked; the unchanged fit() resets
                    # both training RNG streams to init_seed before constructing again.
                    with torch.random.fork_rng(devices=[]):
                        torch.manual_seed(seed)
                        init_model=make_encoder('edge_lr004',p.shape[1])
                        initial=state_hash(init_model.state_dict())
                        parameters=sum(x.numel() for x in init_model.parameters())
                    del init_model
                    if not config['smoke'] and policy in ('random','fps'):
                        assert initial==historical['initial_weights_sha256']
                    initial_hashes.append(initial)
                    probe_seconds=[]
                    def emit(epoch,z,details,state):
                        assert epoch==config['epochs'] and z.shape==(graph.num_nodes,8) and np.isfinite(z).all()
                        t=time.perf_counter()
                        probes,predictions=linear_probes(z,y,masks)
                        torch.save(state,folder/'model.pt')
                        np.savez_compressed(folder/'embeddings.npz',embedding=z,**predictions)
                        artifact_names=('anchors.json','positions.npz','model.pt','embeddings.npz')
                        result=dict(experiment_id=config['experiment_id'],dataset=dataset,seed=seed,
                                    anchor_seed=seed,init_seed=seed,edge_sampling_seed=seed+7103,
                                    policy=policy,device=device,dimension=8,landmarks=p.shape[1],
                                    graph_sha256=meta['graph_sha256'],fields_sha256=array_sha(fields),
                                    initial_weights_sha256=initial,encoder_parameters=parameters,
                                    anchors=info,details=details,probes=probes,
                                    probe_and_save_seconds=time.perf_counter()-t,
                                    artifacts={name:sha(folder/name) for name in artifact_names})
                        write_json(folder/'result.json',result)
                        print(f"DONE {dataset} seed={seed} {policy} valAcc={probes['tuned']['val']['accuracy']:.5f}",flush=True)
                    fit('edge_lr004',graph,p,seed,[config['epochs']],device,emit,100)
                    torch.cuda.empty_cache()
                if len(set(initial_hashes))!=1: raise ValueError('Paired initial weights mismatch')
            except Exception:
                failures.append(dict(dataset=dataset,seed=seed,device=device,traceback=traceback.format_exc()))
                print(failures[-1]['traceback'],flush=True)
    return failures


def write_csv(path,rows):
    if not rows: return
    with path.open('w',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)


def summarize(config):
    from reporting import summarize_results
    return summarize_results(config)


def audit(config):
    output=Path(config['output']); checks=[]
    for dataset in config['datasets']:
        graph,y,masks,meta=load_graph(dataset,0); a=adjacency(graph)
        for seed in config['seeds']:
            group=group_folder(config,dataset,seed); init_hashes=[]
            reference_check(dataset,seed,meta,y,masks)
            with np.load(group/'evaluation_split.npz') as saved:
                np.testing.assert_array_equal(saved['labels'],y.numpy())
                for k,v in masks.items(): np.testing.assert_array_equal(saved[k],v.numpy())
            with np.load(group/'shared_inputs.npz') as saved:
                np.testing.assert_array_equal(saved['five_fields'],five_fields(graph,logarithmic=True).numpy())
                np.testing.assert_array_equal(saved['edge_index'],graph.edge_index.numpy())
            firsts=[]
            for policy in POLICIES:
                folder=group/policy; r=json.loads((folder/'result.json').read_text())
                assert r['experiment_id']==config['experiment_id'] and r['graph_sha256']==meta['graph_sha256']
                for name,digest in r['artifacts'].items(): assert sha(folder/name)==digest
                with np.load(folder/'positions.npz') as saved:
                    ids=saved['landmark_nodes'].copy(); p=saved['positions'].copy(); hops=saved['raw_hops'].copy()
                assert len(ids)==len(set(ids))==min(config['landmarks'],graph.num_nodes)
                recomputed=shortest_path(a,directed=False,unweighted=True,indices=ids).T
                np.testing.assert_array_equal(recomputed,hops)
                np.testing.assert_array_equal(positions_from_hops(recomputed if policy=='random' else np.ascontiguousarray(recomputed)),p)
                assert array_sha(p)==r['anchors']['position_sha256'] and array_sha(hops)==r['anchors']['raw_hops_sha256']
                firsts.append(int(ids[0]))
                priority=np.random.RandomState(seed).choice(graph.num_nodes,graph.num_nodes,replace=False)
                if policy=='random':
                    expected,info=landmark_positions(graph,seed,len(ids))
                    np.testing.assert_array_equal(p,expected.numpy())
                    np.testing.assert_array_equal(ids,info['landmark_nodes'])
                elif policy=='midpoint':
                    symmetric=a.maximum(a.T).tocsr()
                    trace=midpoint.verify_trace(symmetric,ids,recomputed.astype(np.int32),seed,policy)
                    assert trace==r['anchors']['selection_trace']
                    assert r['anchors']['moved_selections']==sum(t['retreat']>0 for t in trace)
                else:
                    assert ids[0]==priority[0]
                    nearest=np.full(graph.num_nodes,np.inf); chosen=np.zeros(graph.num_nodes,dtype=bool)
                    for col,current in enumerate(ids):
                        nearest=np.minimum(nearest,recomputed[:,col]); chosen[current]=True
                        assert r['anchors']['coverage_radius_history'][col]==float(nearest.max())
                        if col+1<len(ids):
                            score=nearest.copy(); score[chosen]=-1
                            assert ids[col+1]==priority[np.argmax(score[priority])]
                nearest=recomputed.min(1)
                assert float(nearest.mean())==r['anchors']['mean_nearest_anchor_hops']
                assert int(nearest.max())==r['anchors']['max_nearest_anchor_hops']
                with torch.random.fork_rng(devices=[]):
                    torch.manual_seed(seed); model=make_encoder('edge_lr004',len(ids))
                    initial=state_hash(model.state_dict())
                assert initial==r['initial_weights_sha256']; init_hashes.append(initial)
                device=r['device']; torch.cuda.set_device(device)
                model=model.to(device)
                state=torch.load(folder/'model.pt',map_location='cpu',weights_only=True)
                model.load_state_dict({k.removeprefix('encoder.'):v for k,v in state.items()},strict=True)
                model.eval()
                with torch.no_grad(): replay=model(graph.to(device),torch.from_numpy(p).to(device)).cpu().numpy()
                with np.load(folder/'embeddings.npz') as saved:
                    z=saved['embedding']; assert z.shape==(graph.num_nodes,8) and np.isfinite(z).all()
                    np.testing.assert_allclose(replay,z,rtol=1e-5,atol=1e-5)
                    probes,predictions=linear_probes(z,y,masks)
                    assert probes==r['probes']
                    for k,v in predictions.items(): np.testing.assert_array_equal(v,saved[k])
                d=r['details']
                assert len(d['history'])==d['epochs']==config['epochs'] and d['lr']==.004
                assert d['positive_walk_pairs_per_epoch']==0 and not d['encoder_uses_class_labels']
                assert d['positive_edges_per_epoch']==min(50000,graph.edge_index.shape[1]//2)
                assert all(h['loss']==h['edge_bce'] and np.isfinite(h['loss']) for h in d['history'])
                assert r['fields_sha256']==array_sha(five_fields(graph,logarithmic=True).numpy())
                assert r['edge_sampling_seed']==seed+7103 and r['dimension']==8
                checks.append(dict(dataset=dataset,seed=seed,policy=policy,checkpoint_max_abs_error=float(np.abs(replay-z).max()),passed=True))
                del model,state,replay; torch.cuda.empty_cache()
            assert len(set(init_hashes))==1 and len(set(firsts))==1
    assert source_hash()==config['source_sha256']
    result=dict(passed=True,checked_fits=len(checks),probe_refits=len(checks)*2,
                graph_split_fields_verified=True,raw_hops_recomputed=True,fps_greedy_independently_verified=True,
                paired_initialization_verified=True,checkpoint_forward_verified=True,predictions_exact=True,checks=checks)
    write_json(output/'audit.json',result)
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--datasets',nargs='+',choices=['Cora','CiteSeer','PubMed','Photo'],default=['Cora','CiteSeer','PubMed','Photo'])
    p.add_argument('--seeds',nargs='+',type=int,default=[0,1,2])
    p.add_argument('--gpus',nargs='+',type=int,default=[0,1])
    p.add_argument('--landmarks',type=int,default=500)
    p.add_argument('--epochs',type=int,default=400)
    p.add_argument('--smoke',action='store_true')
    p.add_argument('--resume',action='store_true')
    p.add_argument('--detach',action='store_true')
    p.add_argument('--report-only',action='store_true')
    args=p.parse_args(); output=args.output.resolve()
    if args.report_only:
        print(summarize(json.loads((output/'config.json').read_text()))); return
    if not output.is_relative_to(ROOT/'outputs') or output==ROOT/'outputs': p.error('Use independent downstream outputs dir')
    if not args.smoke and (args.landmarks!=500 or args.epochs!=400): p.error('Formal experiment fixes 500 anchors and 400 epochs')
    if min(args.landmarks,args.epochs)<1: p.error('Positive budgets required')
    for name in ('datasets','seeds','gpus'):
        if not getattr(args,name) or len(getattr(args,name))!=len(set(getattr(args,name))): p.error('Empty/duplicate '+name)
    output.mkdir(parents=True,exist_ok=True)
    if args.detach:
        stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')
        command=[sys.executable,'-B','-u',str(Path(__file__).resolve())]+[a for a in sys.argv[1:] if a!='--detach']
        logpath=output/f'run_{stamp}.log'
        with logpath.open('x') as log:
            child=subprocess.Popen(command,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True,env=os.environ.copy())
        write_json(output/f'launch_{stamp}.json',dict(pid=child.pid,log=str(logpath),command=command))
        print('Detached PID',child.pid,'log:',logpath); return
    with (output/'.run.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        config=vars(args).copy(); config.update(output=str(output),protocol='geoand_random_fps_midpoint_downstream_v1',split_seed=0,source_sha256=source_hash())
        identity={k:v for k,v in config.items() if k not in ('output','resume','detach','report_only')}
        config['experiment_id']=hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()
        path=output/'config.json'
        if path.exists() and (not args.resume or json.loads(path.read_text())['experiment_id']!=config['experiment_id']): p.error('Existing/incompatible run; resume same configuration')
        write_json(path,config)
        for source in sources():
            dest=output/'source'/source.relative_to(REPO); dest.parent.mkdir(parents=True,exist_ok=True); shutil.copy2(source,dest)
        write_json(output/'environment.json',dict(python=platform.python_version(),torch=torch.__version__,numpy=np.__version__,
                   scipy=scipy.__version__,sklearn=sklearn.__version__,devices={g:torch.cuda.get_device_name(g) for g in args.gpus},
                   CUBLAS_WORKSPACE_CONFIG=os.environ['CUBLAS_WORKSPACE_CONFIG'],threads=1))
        jobs=[(d,s) for d in args.datasets for s in args.seeds]; failures=[]
        assignments=[dict(device=f'cuda:{g}',jobs=jobs[i::len(args.gpus)]) for i,g in enumerate(args.gpus)]
        write_json(output/'assignments.json',assignments)
        with ProcessPoolExecutor(max_workers=len(args.gpus),mp_context=mp.get_context('spawn')) as pool:
            futures=[pool.submit(run_partition,config,a['device'],a['jobs']) for a in assignments if a['jobs']]
            for future in as_completed(futures):
                try: failures.extend(future.result())
                except Exception: failures.append(dict(traceback=traceback.format_exc()))
                write_json(output/'failures.json',failures); summarize(config)
        actual,expected=summarize(config); passed=False
        if not failures and actual==expected:
            try:
                initialize_worker(1)
                with threadpool_limits(limits=1): audit(config)
                passed=True
            except Exception: failures.append(dict(stage='audit',traceback=traceback.format_exc()))
        write_json(output/'failures.json',failures)
        write_json(output/'completion.json',dict(completed=actual,expected=expected,failure_count=len(failures),audit_passed=passed,
                   smoke=args.smoke,finished_utc=datetime.now(timezone.utc).isoformat()))
        if failures or actual!=expected: raise SystemExit('Incomplete experiment; see failures.json')
        print(f'Completed and audited {actual}/{expected}',flush=True)


if __name__=='__main__': main()
