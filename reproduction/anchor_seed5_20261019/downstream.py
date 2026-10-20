"""Add seeds 3/4 to all thirteen downstream anchor-budget rules."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import fcntl
import json
import multiprocessing as mp
import os
from pathlib import Path
import sys
import traceback

import common as shared
sys.path.insert(0,str(shared.PROJECT/'task/downstream_task/anchor_ratio'))
import run as study

OLD=study.ROOT/'outputs/anchor_power13_downstream_20261019'


def check_graph(dataset,graph,labels,masks,meta):
    study.verify_graph_split(OLD,dataset,0,meta,labels,masks)


def audit_record(folder,result,graph,labels,masks,meta):
    assert result['graph_sha256']==meta['graph_sha256'] and result['nodes']==graph.num_nodes
    m=study.count_for(result['policy'],graph.num_nodes)
    assert result['landmarks']==m and result['details']['positive_walk_pairs_per_epoch']==0
    study.np.testing.assert_array_equal(result['positions']['landmark_nodes'],study.np.random.RandomState(result['seed']).choice(graph.num_nodes,m,replace=False))
    state=study.torch.load(folder/'model.pt',map_location='cpu',weights_only=True)
    assert state['encoder.position_projection.0.weight'].shape==(32,m)
    assert len(result['details']['history'])==result['details']['epochs']
    with study.np.load(folder/'embeddings.npz') as saved:
        embedding=saved['embedding'].copy();probes,predictions=study.linear_probes(embedding,labels,masks)
        assert probes==result['probes']
        for k,v in predictions.items():study.np.testing.assert_array_equal(v,saved[k])
    return dict(passed=True,full_probe_replay=True,anchor_identity=True,weights_shape=True,
        embedding_sha256=shared.sha(folder/'embeddings.npz'),checkpoint_sha256=shared.sha(folder/'model.pt'))


def run_group(config,dataset,seed):
    with study.threadpool_limits(limits=1):
        shared.check_own(config);assert study.source_digest()==config['original_source_sha256']
        worker=(mp.current_process()._identity or (1,))[-1]-1
        device=config['devices'][worker%len(config['devices'])];study.torch.cuda.set_device(device)
        graph,labels,masks,meta=study.load_graph(dataset,0);check_graph(dataset,graph,labels,masks,meta)
        group=Path(config['output'])/dataset/f'seed{seed}';group.mkdir(parents=True,exist_ok=True)
        shared.write_json(group/'dataset.json',meta)
        study.np.savez_compressed(group/'evaluation_split.npz',labels=labels.numpy(),**{k:v.numpy() for k,v in masks.items()})
        maximum=max(study.count_for(p,graph.num_nodes) for p in config['policies'])
        prefix=study.np.random.RandomState(seed).choice(graph.num_nodes,maximum,replace=False)
        for policy in config['policies']:
            folder=group/policy;folder.mkdir(exist_ok=True);path=folder/'result.json'
            if path.exists():
                result=json.loads(path.read_text());assert result['experiment_id']==config['experiment_id']
                audit_record(folder,result,graph,labels,masks,meta);continue
            m=study.count_for(policy,graph.num_nodes)
            print(f'START {dataset} seed={seed} policy={policy} anchors={m}',flush=True)
            positions,position_meta=study.landmark_positions(graph,seed,m)
            study.np.testing.assert_array_equal(position_meta['landmark_nodes'],prefix[:m])
            assert study.hashlib.sha256(positions.numpy().tobytes()).hexdigest()==position_meta['position_sha256']
            shared.write_json(folder/'anchors.json',position_meta)
            def emit(epoch,embedding,details,state):
                probes,predictions=study.linear_probes(embedding,labels,masks)
                study.torch.save(state,folder/'model.pt')
                study.np.savez_compressed(folder/'embeddings.npz',embedding=embedding,**predictions)
                with (folder/'history.csv').open('w',newline='') as f:
                    w=csv.DictWriter(f,fieldnames=list(details['history'][0]));w.writeheader();w.writerows(details['history'])
                result=dict(experiment_id=config['experiment_id'],dataset=dataset,seed=seed,policy=policy,
                    method='geoand_'+policy,nodes=graph.num_nodes,landmarks=m,device=device,worker_pid=os.getpid(),
                    graph_sha256=meta['graph_sha256'],original_attributes_used=False,reused_reference=False,
                    details=details,probes=probes,positions=position_meta,
                    landmark_storage='reconstruct_from_graph_seed_and_frozen_source')
                shared.write_json(path,result)
                # Replay the independently saved representation and predictions.
                shared.write_json(folder/'audit.json',audit_record(folder,result,graph,labels,masks,meta))
                print(f"DONE {dataset} seed={seed} policy={policy} val={probes['tuned']['val']['accuracy']:.6f}",flush=True)
            study.fit('edge_lr004',graph,positions,seed,[config['epochs']],device,emit,100)
            del positions;study.torch.cuda.empty_cache()
        return dict(dataset=dataset,seed=seed,complete=True)


def finish(config):
    output=Path(config['output']);records=[];audits=[]
    for dataset in config['datasets']:
        graph,labels,masks,meta=study.load_graph(dataset,0);check_graph(dataset,graph,labels,masks,meta)
        seeds=config['new_seeds'] if config['smoke'] else shared.ALL_SEEDS
        for seed in seeds:
            old=seed in [0,1,2]
            group=(OLD if old else output)/dataset/f'seed{seed}'
            for policy in config['policies']:
                folder=group/policy;result=json.loads((folder/'result.json').read_text())
                assert result['policy']==policy and result['seed']==seed and result['details']['epochs']==config['epochs']
                assert result['experiment_id']==(config['reference_experiment_id'] if old else config['experiment_id'])
                audit=audit_record(folder,result,graph,labels,masks,meta)
                audits.append(dict(dataset=dataset,seed=seed,policy=policy,reused=old,**audit))
                records.append(dict(result=result,reused=old,path=str(folder/'result.json')))
    shared.write_json(output/'fresh_and_reference_audit.json',dict(passed=True,checked_results=len(audits),results=audits))
    if not config['smoke']:shared.summarize_downstream(output,config,records)
    fresh=sum(not r['reused'] for r in records)
    shared.write_json(output/'status.json',dict(status='smoke_complete' if config['smoke'] else 'complete',
        fresh_fits=fresh,reused_fits=len(records)-fresh,total_fits=len(records),seeds=config['all_seeds'],failures=0))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True);parser.add_argument('--devices',nargs='+',default=['cuda:1'])
    parser.add_argument('--workers',type=int,default=3);parser.add_argument('--epochs',type=int,default=400)
    parser.add_argument('--datasets',nargs='+',default=shared.DATASETS,choices=shared.DATASETS)
    parser.add_argument('--new-seeds',nargs='+',type=int,default=shared.NEW_SEEDS)
    parser.add_argument('--policies',nargs='+',default=list(shared.POLICIES),choices=shared.POLICIES)
    parser.add_argument('--smoke',action='store_true');parser.add_argument('--resume',action='store_true')
    args=parser.parse_args()
    if not args.smoke:assert args.epochs==400 and args.new_seeds==[3,4] and args.policies==list(shared.POLICIES)
    assert args.workers>0 and len(set(args.new_seeds))==len(args.new_seeds)
    old=json.loads((OLD/'config.json').read_text());assert json.loads((OLD/'status.json').read_text())['status']=='complete'
    assert study.source_digest()==old['source_sha256']
    output=args.output.resolve();assert output.is_relative_to(study.ROOT/'outputs') and output!=study.ROOT/'outputs'
    output.mkdir(parents=True,exist_ok=True)
    with (output/'.run.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        config=dict(output=str(output),reference=str(OLD),datasets=args.datasets,new_seeds=args.new_seeds,
            all_seeds=shared.ALL_SEEDS,policies=args.policies,epochs=args.epochs,lr=.004,devices=args.devices,
            workers=args.workers,smoke=args.smoke,original_source_sha256=study.source_digest(),driver_hashes=shared.own_hashes(),
            reference_experiment_id=old['experiment_id'],storage='full_models_and_embeddings_no_redundant_position_matrices')
        shared.initialize_output(output,config,args.resume,study.source_files(),study.ROOT)
        shared.write_json(output/'numerical_source_audit.json',dict(passed=True,symbols=study.check_numerical_source()))
        shared.write_json(output/'environment.json',dict(pid=os.getpid(),started_utc=shared.utc_now(),devices=args.devices,
            python=sys.version,torch=study.torch.__version__,numpy=study.np.__version__))
        shared.write_json(output/'status.json',dict(status='running',expected_new_fits=len(args.datasets)*len(args.new_seeds)*len(args.policies)))
        failures=[]
        with ProcessPoolExecutor(max_workers=args.workers,mp_context=mp.get_context('spawn'),initializer=study.initialize_worker,initargs=(1,)) as pool:
            jobs={pool.submit(run_group,config,d,s):(d,s) for d in args.datasets for s in args.new_seeds}
            for job in as_completed(jobs):
                try:print(job.result(),flush=True)
                except Exception:
                    error=dict(job=jobs[job],traceback=traceback.format_exc());failures.append(error);print(error,flush=True)
                shared.write_json(output/'progress.json',dict(completed_fits=len(list(output.glob('*/*/*/result.json'))),failures=len(failures)))
        if failures:
            shared.write_json(output/'status.json',dict(status='failed',failures=failures));raise SystemExit(1)
        study.torch.set_num_threads(1)
        try:
            with study.threadpool_limits(limits=1):finish(config)
        except Exception:
            shared.write_json(output/'status.json',dict(status='failed',phase='audit_or_summary',traceback=traceback.format_exc()));raise


if __name__=='__main__':main()
