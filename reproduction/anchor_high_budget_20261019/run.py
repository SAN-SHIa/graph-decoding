"""Extend both anchor experiments to N with unchanged numerical training calls."""
import argparse
from concurrent.futures import ProcessPoolExecutor,as_completed
import csv
from datetime import datetime,timezone
import fcntl
import hashlib
import importlib.util
import json
import multiprocessing as mp
import os
from pathlib import Path
import shutil
import sys
import time
import traceback

import numpy as np
import torch
from threadpoolctl import threadpool_limits

HERE=Path(__file__).resolve().parent
PROJECT=HERE.parents[1]
spec=importlib.util.spec_from_file_location('high_budget_rules',HERE/'budget_rules.py')
rules=importlib.util.module_from_spec(spec);spec.loader.exec_module(rules)
SEEDS=[0,1,2,3,4]
DATASETS=['Cora','CiteSeer','PubMed','Photo']

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def write_json(path,value):
    path=Path(path);temp=path.with_suffix('.tmp')
    temp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n');temp.replace(path)
def now():return datetime.now(timezone.utc).isoformat()
def own_hashes():return {str(HERE/name):sha(HERE/name) for name in ['run.py','budget_rules.py','PLAN.md']}
def load_study(task):
    relative='task/geoand/experiments/anchor_sensitivity/run.py' if task=='geometry' else 'task/downstream_task/anchor_ratio/run.py'
    path=PROJECT/relative
    if task=='downstream':sys.path.insert(0,str(path.parent))
    spec=importlib.util.spec_from_file_location('high_numerics_'+task,path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module
def source_digest(study,task):return study.digest_sources() if task=='geometry' else study.source_digest()
def initialize_worker():
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
def ensure_space():
    free=shutil.disk_usage(PROJECT).free
    if free<180*2**20:raise RuntimeError(f'Stopping before fit: disk free {free/2**20:.1f} MiB below reserve')

def prepared_geometry(study,dataset,seed):
    old5=PROJECT/'task/geoand/outputs/anchor_seed5_geometry_20261019'
    if seed<3:
        old3=json.loads((Path(json.loads((old5/'config.json').read_text())['reference'])/'config.json').read_text())
        path=Path(old3['reference'])/dataset/f'seed{seed}'/'prepared.pt'
        prepared=torch.load(path,map_location='cpu',weights_only=False)
        source=dict(path=str(path),sha256=sha(path))
    else:
        group=old5/dataset/f'seed{seed}';meta=json.loads((group/'dataset.json').read_text())
        path=group/'graph_inputs.npz';assert sha(path)==meta['graph_inputs_sha256']
        with np.load(path) as saved:
            x=saved['coordinates'].copy()
            indices={k:torch.from_numpy(saved[k+'_indices'].copy()) for k in ['train','val','test']}
            graphs={tag:dict(components=g['components'],graph_sha256=g['graph_sha256'],
                edge_index=torch.from_numpy(saved[tag+'_edges'].copy()),fields=torch.from_numpy(saved[tag+'_fields'].copy()))
                for tag,g in meta['graphs'].items()}
        prepared=dict(n=meta['nodes'],x=x,indices=indices,graphs=graphs,
            coordinates_sha256=meta['coordinates_sha256'],split_sha256=meta['split_sha256'])
        source=dict(path=str(path),sha256=sha(path),metadata=str(group/'dataset.json'))
    assert study.array_hash(prepared['x'])==prepared['coordinates_sha256']
    assert study.array_hash(*(prepared['indices'][k].numpy() for k in ['train','val','test']))==prepared['split_sha256']
    for graph in prepared['graphs'].values():
        assert study.array_hash(graph['edge_index'].numpy())==graph['graph_sha256']
    return prepared,source

def replay_geometry(study,folder,result,prepared,tag):
    with np.load(folder/'predictions.npz') as saved:
        rec=torch.from_numpy(saved['reconstruction'].copy());anchors=saved['anchor_nodes'].copy()
    n,m=prepared['n'],result['anchors']
    assert rec.shape==(n,2) and torch.isfinite(rec).all()
    np.testing.assert_array_equal(anchors,np.random.RandomState(result['seed']).choice(n,m,replace=False))
    truth=torch.as_tensor(prepared['x'],dtype=torch.float32)
    for part in ['train','val']:
        idx=prepared['indices'][part]
        np.testing.assert_allclose(float(study.dG(truth[idx],rec[idx])),result[part+'_dG'],rtol=1e-5,atol=1e-7)
    state=torch.load(folder/'model.pt',map_location='cpu',weights_only=True)
    assert state['position_projection.0.weight'].shape==(32,m)
    assert result['graph_sha256']==prepared['graphs'][tag]['graph_sha256']
    assert result['split_sha256']==prepared['split_sha256']
    return dict(passed=True,predictions_replayed=True,anchor_identity=True,
        checkpoint_sha256=sha(folder/'model.pt'),predictions_sha256=sha(folder/'predictions.npz'))

def replay_downstream(study,folder,result,labels,masks,meta):
    assert result['nodes']==meta['nodes'] and result['graph_sha256']==meta['graph_sha256']
    m=result['landmarks'];n=result['nodes']
    np.testing.assert_array_equal(result['positions']['landmark_nodes'],np.random.RandomState(result['seed']).choice(n,m,replace=False))
    with np.load(folder/'embeddings.npz') as saved:
        embedding=saved['embedding'].copy();probes,predictions=study.linear_probes(embedding,labels,masks)
        assert probes==result['probes']
        for k,v in predictions.items():np.testing.assert_array_equal(v,saved[k])
    state=torch.load(folder/'model.pt',map_location='cpu',weights_only=True)
    assert state['encoder.position_projection.0.weight'].shape==(32,m)
    return dict(passed=True,full_probe_replay=True,anchor_identity=True,
        checkpoint_sha256=sha(folder/'model.pt'),embedding_sha256=sha(folder/'embeddings.npz'))

def alias(folder,policy,target,result,config):
    folder.mkdir(exist_ok=True)
    write_json(folder/'alias.json',dict(record_kind='equivalent_budget_alias',experiment_id=config['experiment_id'],
        policy=policy,canonical_policy=result['policy'],anchors=result.get('anchors',result.get('landmarks')),
        canonical_result=str(target/'result.json'),canonical_result_sha256=sha(target/'result.json'),
        reason='same actual count, seeded anchor order, model and numerical protocol; no additional fit'))

def run_geometry(config,dataset,seed,device,study):
    group=Path(config['output'])/dataset/f'seed{seed}';group.mkdir(parents=True,exist_ok=True)
    prepared,source=prepared_geometry(study,dataset,seed);n=prepared['n']
    write_json(group/'input_reference.json',dict(dataset=dataset,seed=seed,nodes=n,**source))
    canonical=rules.canonical_budgets(n,config['policies'])
    for tag,graph in prepared['graphs'].items():
        folder=group/tag;folder.mkdir(exist_ok=True)
        if graph['components']!=1:
            write_json(folder/'unsupported.json',dict(dataset=dataset,seed=seed,graph=tag,
                components=graph['components'],policies=config['policies'],reason='disconnected_graph'));continue
        needed=[p for p in config['policies'] if canonical[p]==p and not (folder/p/'result.json').exists()]
        positions=None;metadata=None
        if needed:
            print(f'PREPROCESS {dataset} seed={seed} {tag} anchors={n}',flush=True)
            positions,metadata=study.landmark_features(graph['edge_index'],n,n,seed)
            check=min(n,71)
            small,small_meta=study.landmark_features(graph['edge_index'],n,check,seed)
            np.testing.assert_array_equal(positions[:,:check].numpy(),small.numpy())
            np.testing.assert_array_equal(metadata['landmark_nodes'][:check],small_meta['landmark_nodes'])
            write_json(folder/'shared_preprocessing.json',dict(anchors=n,
                preprocessing_seconds=metadata['preprocessing_seconds'],position_sha256=metadata['position_sha256'],
                prefix_exactly_verified_columns=check,storage='RAM only; graph/seed/source retained'))
        for policy in config['policies']:
            dest=folder/policy;dest.mkdir(exist_ok=True)
            if canonical[policy]!=policy:
                target=folder/canonical[policy];r=json.loads((target/'result.json').read_text())
                alias(dest,policy,target,r,config);continue
            path=dest/'result.json'
            if path.exists():
                result=json.loads(path.read_text());assert result['experiment_id']==config['experiment_id']
                write_json(dest/'audit.json',replay_geometry(study,dest,result,prepared,tag));continue
            ensure_space();m=rules.count_for(policy,n)
            features=positions[:,:m].contiguous();selected=np.random.RandomState(seed).choice(n,m,replace=False)
            np.testing.assert_array_equal(selected,metadata['landmark_nodes'][:m])
            print(f'START {dataset} seed={seed} {tag} {policy} m={m} device={device}',flush=True)
            start=time.perf_counter()
            rec,state,history,stats=study.fit_geometry(prepared['x'],graph['fields'],graph['edge_index'],features,
                prepared['indices'],seed,config['epochs'],device)
            torch.save(state,dest/'model.pt')
            np.savez_compressed(dest/'predictions.npz',reconstruction=rec,anchor_nodes=selected)
            with (dest/'history.csv').open('w',newline='') as handle:
                w=csv.writer(handle);w.writerow(['epoch','train_dG']);w.writerows(history)
            result=dict(experiment_id=config['experiment_id'],dataset=dataset,seed=seed,graph=tag,policy=policy,
                anchors=m,nodes=n,epochs=config['epochs'],device=device,worker_pid=os.getpid(),
                graph_sha256=graph['graph_sha256'],split_sha256=prepared['split_sha256'],
                coordinates_sha256=prepared['coordinates_sha256'],positions_sha256=study.array_hash(features.numpy()),
                anchor_nodes=selected.tolist(),preprocessing_mode='shared_N_anchor_prefix',**stats)
            result['fit_evaluate_save_seconds']=time.perf_counter()-start
            write_json(path,result)
            write_json(dest/'audit.json',replay_geometry(study,dest,result,prepared,tag))
            result['fit_evaluate_save_audit_seconds']=time.perf_counter()-start;write_json(path,result)
            print(f'DONE {dataset} seed={seed} {tag} {policy} val_dG={stats["val_dG"]:.8g}',flush=True)
            del features,rec,state;torch.cuda.empty_cache()
        del positions
    return dict(dataset=dataset,seed=seed,complete=True)

def run_downstream(config,dataset,seed,device,study):
    graph,labels,masks,meta=study.load_graph(dataset,0)
    reference=PROJECT/'task/downstream_task/outputs/anchor_power13_downstream_20261019'
    study.verify_graph_split(reference,dataset,0,meta,labels,masks)
    group=Path(config['output'])/dataset/f'seed{seed}';group.mkdir(parents=True,exist_ok=True)
    write_json(group/'dataset.json',meta)
    np.savez_compressed(group/'evaluation_split.npz',labels=labels.numpy(),**{k:v.numpy() for k,v in masks.items()})
    n=graph.num_nodes;canonical=rules.canonical_budgets(n,config['policies'])
    full_prefix=np.random.RandomState(seed).choice(n,n,replace=False)
    for policy in config['policies']:
        folder=group/policy;folder.mkdir(exist_ok=True);path=folder/'result.json'
        if canonical[policy]!=policy:
            target=group/canonical[policy];r=json.loads((target/'result.json').read_text())
            alias(folder,policy,target,r,config);continue
        if path.exists():
            result=json.loads(path.read_text());assert result['experiment_id']==config['experiment_id']
            write_json(folder/'audit.json',replay_downstream(study,folder,result,labels,masks,meta));continue
        ensure_space();m=rules.count_for(policy,n);started=time.perf_counter()
        print(f'START {dataset} seed={seed} {policy} m={m} device={device}',flush=True)
        positions,position_meta=study.landmark_positions(graph,seed,m)
        np.testing.assert_array_equal(position_meta['landmark_nodes'],full_prefix[:m])
        write_json(folder/'anchors.json',position_meta)
        def emit(epoch,embedding,details,state):
            probes,predictions=study.linear_probes(embedding,labels,masks)
            torch.save(state,folder/'model.pt')
            np.savez_compressed(folder/'embeddings.npz',embedding=embedding,**predictions)
            with (folder/'history.csv').open('w',newline='') as handle:
                writer=csv.DictWriter(handle,fieldnames=list(details['history'][0]));writer.writeheader();writer.writerows(details['history'])
            result=dict(experiment_id=config['experiment_id'],dataset=dataset,seed=seed,policy=policy,
                method='geoand_'+policy,nodes=n,landmarks=m,device=device,worker_pid=os.getpid(),
                graph_sha256=meta['graph_sha256'],original_attributes_used=False,reused_reference=False,
                details=details,probes=probes,positions=position_meta,
                representation_seconds=details['training_seconds']+position_meta['preprocessing_seconds'],
                preprocessing_mode='independently_computed_per_unique_budget')
            result['preprocess_train_probe_save_seconds']=time.perf_counter()-started;write_json(path,result)
            write_json(folder/'audit.json',replay_downstream(study,folder,result,labels,masks,meta))
            result['preprocess_train_probe_save_audit_seconds']=time.perf_counter()-started;write_json(path,result)
            print(f'DONE {dataset} seed={seed} {policy} val={probes["tuned"]["val"]["accuracy"]:.6f}',flush=True)
        study.fit('edge_lr004',graph,positions,seed,[config['epochs']],device,emit,100)
        del positions;torch.cuda.empty_cache()
    return dict(dataset=dataset,seed=seed,complete=True)

def run_group(config,dataset,seed):
    with threadpool_limits(limits=1):
        assert own_hashes()==config['driver_hashes']
        study=load_study(config['task'])
        assert source_digest(study,config['task'])==config['original_source_sha256']
        torch.cuda.set_device(config['device'])
        function=run_geometry if config['task']=='geometry' else run_downstream
        return function(config,dataset,seed,config['device'],study)

def progress(config,failures):
    root=Path(config['output']);result=list(root.glob('*/seed*/*/result.json')) if config['task']=='downstream' else list(root.glob('*/seed*/*/*/result.json'))
    aliases=list(root.glob('*/seed*/*/alias.json')) if config['task']=='downstream' else list(root.glob('*/seed*/*/*/alias.json'))
    write_json(root/'progress.json',dict(updated_utc=now(),fresh_fits=len(result),equivalent_aliases=len(aliases),
        logical_results=len(result)+len(aliases),expected_logical_results=config['expected_logical_results'],failures=failures))

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task',choices=['geometry','downstream'],required=True)
    parser.add_argument('--device',required=True);parser.add_argument('--workers',type=int,default=3)
    parser.add_argument('--output',type=Path);parser.add_argument('--resume',action='store_true')
    parser.add_argument('--smoke',action='store_true')
    args=parser.parse_args();study=load_study(args.task)
    datasets=list(study.DATASET_K) if args.task=='geometry' else DATASETS
    seeds=SEEDS
    if args.smoke:datasets=['moon'] if args.task=='geometry' else ['Cora'];seeds=[0]
    old5=PROJECT/('task/geoand/outputs/anchor_seed5_geometry_20261019' if args.task=='geometry' else 'task/downstream_task/outputs/anchor_seed5_downstream_20261019')
    reference=json.loads((old5/'config.json').read_text())
    assert source_digest(study,args.task)==reference['original_source_sha256']
    if args.task=='downstream':study.check_numerical_source()
    output=args.output or PROJECT/('task/geoand/outputs/anchor_high_budget_geometry_20261019' if args.task=='geometry' else 'task/downstream_task/outputs/anchor_high_budget_downstream_20261019')
    output=output.resolve();output.mkdir(parents=True,exist_ok=True)
    with (output/'.run.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        policies=['sqrt70','power1_1'] if args.smoke else list(rules.NEW_POLICIES)
        config=dict(task=args.task,output=str(output),datasets=datasets,seeds=seeds,policies=policies,
            epochs=(2 if args.smoke else 100) if args.task=='geometry' else (2 if args.smoke else 400),
            device=args.device,workers=args.workers,smoke=args.smoke,driver_hashes=own_hashes(),
            original_source_sha256=source_digest(study,args.task),old_five_seed_reference=str(old5),
            expected_logical_results=(2*len(datasets) if args.task=='geometry' else len(datasets))*len(seeds)*len(policies))
        identity={k:v for k,v in config.items() if k not in ['output','device','workers','expected_logical_results']}
        config['experiment_id']=hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()
        if (output/'config.json').exists():
            assert args.resume and json.loads((output/'config.json').read_text())['experiment_id']==config['experiment_id']
        write_json(output/'config.json',config)
        for file in study.source_files():
            target=output/'source/original'/file.relative_to(study.ROOT);target.parent.mkdir(parents=True,exist_ok=True)
            if not target.exists():shutil.copy2(file,target)
            else:assert sha(file)==sha(target)
        for name in ['run.py','budget_rules.py','PLAN.md']:
            target=output/'source/extension'/name;target.parent.mkdir(parents=True,exist_ok=True)
            if not target.exists():shutil.copy2(HERE/name,target)
            else:assert sha(HERE/name)==sha(target)
        write_json(output/'environment.json',dict(started_utc=now(),pid=os.getpid(),torch=torch.__version__,numpy=np.__version__))
        write_json(output/'status.json',dict(status='running',started_utc=now()))
        failures=[]
        with ProcessPoolExecutor(max_workers=args.workers,mp_context=mp.get_context('spawn'),initializer=initialize_worker) as pool:
            jobs={pool.submit(run_group,config,d,s):(d,s) for d in datasets for s in seeds}
            for job in as_completed(jobs):
                try:print(job.result(),flush=True)
                except Exception:
                    error=dict(job=jobs[job],traceback=traceback.format_exc());failures.append(error);print(error,flush=True)
                progress(config,len(failures))
        if failures:
            write_json(output/'status.json',dict(status='failed',failures=failures,finished_utc=now()));raise SystemExit(1)
        unsupported=len(list(output.glob('*/seed*/*/unsupported.json')))*len(policies) if args.task=='geometry' else 0
        config['expected_logical_results']-=unsupported
        progress(config,0);state=json.loads((output/'progress.json').read_text())
        assert state['logical_results']==config['expected_logical_results']
        write_json(output/'status.json',dict(status='smoke_complete' if args.smoke else 'complete',
            **{k:state[k] for k in ['fresh_fits','equivalent_aliases','logical_results']},unsupported_logical_results=unsupported,finished_utc=now()))

if __name__=='__main__':main()
