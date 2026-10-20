"""Generate the original seed-3/4 geometry graphs and extend all rules to five seeds."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import fcntl
import json
import multiprocessing as mp
import os
from pathlib import Path
import sys
import tempfile
import traceback

import common as shared
sys.path.insert(0,str(shared.PROJECT/'task/geoand/experiments/anchor_sensitivity'))
import run as study

OLD=study.ROOT/'outputs/anchor_power13_geometry_20261019'


def store_inputs(group,prepared,config,dataset,seed):
    arrays=dict(coordinates=prepared['x'],**{k+'_indices':v.numpy() for k,v in prepared['indices'].items()})
    info={}
    for tag,graph in prepared['graphs'].items():
        arrays[tag+'_edges']=graph['edge_index'].numpy();arrays[tag+'_fields']=graph['fields'].numpy()
        info[tag]=dict(components=graph['components'],graph_sha256=graph['graph_sha256'],
            fields_sha256=study.array_hash(graph['fields'].numpy()))
    target=group/'graph_inputs.npz';temp=target.with_suffix('.tmp')
    with temp.open('wb') as f:study.np.savez_compressed(f,**arrays)
    temp.replace(target)
    shared.write_json(group/'dataset.json',dict(dataset=dataset,seed=seed,nodes=prepared['n'],
        graph_generation_seed=seed,requested_nodes=config['n'],graphs=info,coordinates_sha256=prepared['coordinates_sha256'],
        split_sha256=prepared['split_sha256'],split_sizes={k:len(v) for k,v in prepared['indices'].items()},
        graph_inputs_sha256=shared.sha(target),generator_source_sha256=config['original_source_sha256']))


def load_inputs(group,config):
    meta=json.loads((group/'dataset.json').read_text());path=group/'graph_inputs.npz'
    assert meta['generator_source_sha256']==config['original_source_sha256'] and shared.sha(path)==meta['graph_inputs_sha256']
    with study.np.load(path) as saved:
        x=saved['coordinates'].copy();indices={k:study.torch.from_numpy(saved[k+'_indices'].copy()) for k in ['train','val','test']}
        graphs={tag:dict(components=g['components'],graph_sha256=g['graph_sha256'],
            edge_index=study.torch.from_numpy(saved[tag+'_edges'].copy()),fields=study.torch.from_numpy(saved[tag+'_fields'].copy()))
            for tag,g in meta['graphs'].items()}
    assert study.array_hash(x)==meta['coordinates_sha256']
    assert study.array_hash(*(indices[k].numpy() for k in ['train','val','test']))==meta['split_sha256']
    for tag,graph in graphs.items():
        assert study.array_hash(graph['edge_index'].numpy())==graph['graph_sha256']
        assert study.array_hash(graph['fields'].numpy())==meta['graphs'][tag]['fields_sha256']
    return dict(n=meta['nodes'],x=x,indices=indices,graphs=graphs,coordinates_sha256=meta['coordinates_sha256'],split_sha256=meta['split_sha256'])


def audit_case(folder,result,prepared,tag):
    m=shared.rules.count_for(result['policy'],prepared['n'])
    assert result['nodes']==prepared['n'] and result['anchors']==m
    assert result['graph_sha256']==prepared['graphs'][tag]['graph_sha256']
    assert result['split_sha256']==prepared['split_sha256'] and result['coordinates_sha256']==prepared['coordinates_sha256']
    with study.np.load(folder/'predictions.npz') as saved:
        rec=study.torch.from_numpy(saved['reconstruction'].copy())
        selected=saved['anchor_nodes'].copy()
    study.np.testing.assert_array_equal(selected,study.np.random.RandomState(result['seed']).choice(prepared['n'],m,replace=False))
    assert rec.shape==(prepared['n'],2) and study.torch.isfinite(rec).all()
    truth=study.torch.as_tensor(prepared['x'],dtype=study.torch.float32)
    for part in ['train','val']:
        idx=prepared['indices'][part]
        study.np.testing.assert_allclose(float(study.dG(truth[idx],rec[idx])),result[part+'_dG'],rtol=1e-5,atol=1e-7)
    state=study.torch.load(folder/'model.pt',map_location='cpu',weights_only=True)
    assert state['position_projection.0.weight'].shape==(32,m)
    with (folder/'history.csv').open() as f:assert len(list(csv.DictReader(f)))==result['epochs']
    return dict(passed=True,replayed_train_val_dG=True,graph_split_identity=True,anchor_identity=True,
        projection_shape=True,checkpoint_sha256=shared.sha(folder/'model.pt'),prediction_sha256=shared.sha(folder/'predictions.npz'))


def run_group(config,dataset,seed):
    with study.threadpool_limits(limits=1):
        shared.check_own(config);assert study.digest_sources()==config['original_source_sha256']
        worker=(mp.current_process()._identity or (1,))[-1]-1
        device=config['devices'][worker%len(config['devices'])];study.torch.cuda.set_device(device)
        group=Path(config['output'])/dataset/f'seed{seed}';group.mkdir(parents=True,exist_ok=True)
        if (group/'graph_inputs.npz').exists() and (group/'dataset.json').exists():
            prepared=load_inputs(group,config)
        else:
            print(f'GENERATE {dataset} seed={seed}',flush=True)
            with tempfile.TemporaryDirectory(prefix='yanglei_geo_seed5_',dir='/dev/shm') as temp:
                prepared=study.prepare(config,dataset,seed,Path(temp))
                store_inputs(group,prepared,config,dataset,seed)
            # Independently verify the durable lossless compressed input archive.
            prepared=load_inputs(group,config)
        for tag,graph in prepared['graphs'].items():
            folder=group/tag;folder.mkdir(exist_ok=True)
            if graph['components']!=1:
                shared.write_json(folder/'unsupported.json',dict(dataset=dataset,seed=seed,graph=tag,
                    components=graph['components'],reason='disconnected_graph',policies=config['policies']))
                print(f'UNSUPPORTED {dataset} seed={seed} {tag} components={graph["components"]}',flush=True);continue
            maximum=max(shared.rules.count_for(p,prepared['n']) for p in config['policies'])
            print(f'PREPROCESS {dataset} seed={seed} {tag} max_anchors={maximum}',flush=True)
            positions,metadata=study.landmark_features(graph['edge_index'],prepared['n'],maximum,seed)
            shared.write_json(folder/'anchors.json',metadata)
            for policy in config['policies']:
                dest=folder/policy;dest.mkdir(exist_ok=True);path=dest/'result.json'
                if path.exists():
                    result=json.loads(path.read_text());assert result['experiment_id']==config['experiment_id']
                    audit_case(dest,result,prepared,tag);continue
                m=shared.rules.count_for(policy,prepared['n']);features=positions[:,:m].contiguous()
                selected=study.np.random.RandomState(seed).choice(prepared['n'],m,replace=False)
                study.np.testing.assert_array_equal(selected,metadata['landmark_nodes'][:m])
                print(f'START {dataset} seed={seed} {tag} policy={policy} anchors={m}',flush=True)
                rec,state,history,stats=study.fit_geometry(prepared['x'],graph['fields'],graph['edge_index'],features,
                    prepared['indices'],seed,config['epochs'],device)
                study.torch.save(state,dest/'model.pt')
                study.np.savez_compressed(dest/'predictions.npz',reconstruction=rec,anchor_nodes=selected)
                with (dest/'history.csv').open('w',newline='') as f:
                    w=csv.writer(f);w.writerow(['epoch','train_dG']);w.writerows(history)
                result=dict(experiment_id=config['experiment_id'],dataset=dataset,seed=seed,graph=tag,policy=policy,
                    anchors=m,nodes=prepared['n'],epochs=config['epochs'],device=device,worker_pid=os.getpid(),
                    graph_sha256=graph['graph_sha256'],split_sha256=prepared['split_sha256'],
                    coordinates_sha256=prepared['coordinates_sha256'],positions_sha256=study.array_hash(features.numpy()),
                    anchor_nodes=selected.tolist(),landmark_storage='reconstruct_from_saved_graph_seed_and_source',**stats)
                shared.write_json(path,result);shared.write_json(dest/'audit.json',audit_case(dest,result,prepared,tag))
                print(f'DONE {dataset} seed={seed} {tag} policy={policy} val_dG={stats["val_dG"]:.8g}',flush=True)
                study.torch.cuda.empty_cache()
        return dict(dataset=dataset,seed=seed,complete=True)


def finish(config):
    output=Path(config['output']);old_config=json.loads((OLD/'config.json').read_text())
    records=[];audits=[];unsupported=[]
    seeds=config['new_seeds'] if config['smoke'] else shared.ALL_SEEDS
    for dataset in config['datasets']:
        for seed in seeds:
            reused=seed in [0,1,2]
            if reused:
                prepared=study.torch.load(Path(old_config['reference'])/dataset/f'seed{seed}'/'prepared.pt',map_location='cpu',weights_only=False)
                base=OLD
            else:prepared=load_inputs(output/dataset/f'seed{seed}',config);base=output
            for tag,graph in prepared['graphs'].items():
                if graph['components']!=1:
                    unsupported.append(dict(dataset=dataset,seed=seed,graph=tag,components=graph['components'],reused=reused));continue
                for policy in config['policies']:
                    folder=base/dataset/f'seed{seed}'/tag/policy;result=json.loads((folder/'result.json').read_text())
                    assert result['seed']==seed and result['policy']==policy and result['epochs']==config['epochs']
                    assert result['experiment_id']==(config['reference_experiment_id'] if reused else config['experiment_id'])
                    audit=audit_case(folder,result,prepared,tag)
                    audits.append(dict(dataset=dataset,seed=seed,graph=tag,policy=policy,reused=reused,**audit))
                    records.append(dict(result=result,reused=reused,path=str(folder/'result.json')))
    shared.write_json(output/'fresh_and_reference_audit.json',dict(passed=True,checked_results=len(audits),results=audits))
    shared.write_json(output/'unsupported.json',unsupported)
    if not config['smoke']:
        rows=[];runs=[]
        conditions=sorted({(r['result']['dataset'],r['result']['graph']) for r in records})
        for dataset,tag in conditions:
            for policy in config['policies']:
                batch=[r for r in records if r['result']['dataset']==dataset and r['result']['graph']==tag and r['result']['policy']==policy]
                assert sorted(r['result']['seed'] for r in batch)==shared.ALL_SEEDS,('Unexpected partially disconnected condition',dataset,tag)
                rr=[r['result'] for r in batch];values=[r['val_dG'] for r in rr]
                rows.append(dict(dataset=dataset,graph=tag,policy=policy,n=5,nodes=rr[0]['nodes'],anchors=rr[0]['anchors'],
                    val_dG_mean=float(study.np.mean(values)),val_dG_std=float(study.np.std(values,ddof=1))))
                for r in batch:
                    result={k:v for k,v in r['result'].items() if k!='anchor_nodes'}
                    runs.append(dict(result,reused_reference=r['reused'],source_result=r['path']))
        shared.write_csv(output/'validation_summary.csv',rows)
        shared.write_json(output/'all_runs.json',runs)
        shared.write_json(output/'result_provenance.json',[dict(path=r['path'],reused=r['reused'],sha256=shared.sha(r['path'])) for r in records])
        baseline={c:float(study.np.exp(study.np.mean([study.np.log(r['val_dG_mean']) for r in rows if (r['dataset'],r['graph'])==c]))) for c in conditions}
        ranking=[]
        for policy in config['policies']:
            batch=[r for r in rows if r['policy']==policy]
            ranking.append(dict(policy=policy,label=shared.rules.LABELS[policy],mean_anchors=float(study.np.mean([r['anchors'] for r in batch])),
                relative_validation_geomean=float(study.np.exp(study.np.mean([study.np.log(r['val_dG_mean']/baseline[(r['dataset'],r['graph'])]) for r in batch])))))
        shared.write_json(output/'selection.json',dict(uses_test=False,ranking=ranking,
            best_validation=min(ranking,key=lambda r:r['relative_validation_geomean']),
            normalization='within-condition geometric mean over all thirteen five-seed rule means'))
    fresh=sum(not r['reused'] for r in records)
    shared.write_json(output/'status.json',dict(status='smoke_complete' if config['smoke'] else 'complete',
        fresh_fits=fresh,reused_fits=len(records)-fresh,total_fits=len(records),seeds=config['all_seeds'],
        unsupported_new_fits=sum(not r['reused'] for r in unsupported)*len(config['policies']),failures=0))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True);parser.add_argument('--devices',nargs='+',default=['cuda:3'])
    parser.add_argument('--workers',type=int,default=6);parser.add_argument('--epochs',type=int,default=100)
    parser.add_argument('--datasets',nargs='+',default=list(study.DATASET_K),choices=list(study.DATASET_K))
    parser.add_argument('--new-seeds',nargs='+',type=int,default=shared.NEW_SEEDS)
    parser.add_argument('--policies',nargs='+',default=list(shared.POLICIES),choices=shared.POLICIES)
    parser.add_argument('--smoke',action='store_true');parser.add_argument('--resume',action='store_true')
    args=parser.parse_args()
    if not args.smoke:assert args.epochs==100 and args.new_seeds==[3,4] and args.policies==list(shared.POLICIES)
    assert args.workers>0
    old=json.loads((OLD/'config.json').read_text());assert json.loads((OLD/'status.json').read_text())['status']=='complete'
    assert study.digest_sources()==old['source_sha256']
    base=json.loads((Path(old['reference'])/'config.json').read_text())
    output=args.output.resolve();assert output.is_relative_to(study.ROOT/'outputs') and output!=study.ROOT/'outputs'
    output.mkdir(parents=True,exist_ok=True)
    with (output/'.run.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        config=dict(output=str(output),reference=str(OLD),datasets=args.datasets,new_seeds=args.new_seeds,all_seeds=shared.ALL_SEEDS,
            policies=args.policies,epochs=args.epochs,lr=.002,n=base['n'],devices=args.devices,workers=args.workers,smoke=args.smoke,
            original_source_sha256=study.digest_sources(),driver_hashes=shared.own_hashes(),reference_experiment_id=old['experiment_id'],
            storage='lossless_compressed_graph_inputs_full_models_predictions_no_position_matrices')
        shared.initialize_output(output,config,args.resume,study.source_files(),study.ROOT)
        shared.write_json(output/'environment.json',dict(pid=os.getpid(),started_utc=shared.utc_now(),devices=args.devices,
            python=sys.version,torch=study.torch.__version__,numpy=study.np.__version__))
        shared.write_json(output/'status.json',dict(status='running',requested_new_fits=len(args.datasets)*len(args.new_seeds)*2*len(args.policies)))
        failures=[]
        with ProcessPoolExecutor(max_workers=args.workers,mp_context=mp.get_context('spawn'),initializer=study.initialize_worker,initargs=(1,)) as pool:
            jobs={pool.submit(run_group,config,d,s):(d,s) for d in args.datasets for s in args.new_seeds}
            for job in as_completed(jobs):
                try:print(job.result(),flush=True)
                except Exception:
                    error=dict(job=jobs[job],traceback=traceback.format_exc());failures.append(error);print(error,flush=True)
                shared.write_json(output/'progress.json',dict(completed_fits=len(list(output.glob('*/*/*/*/result.json'))),failures=len(failures)))
        if failures:
            shared.write_json(output/'status.json',dict(status='failed',failures=failures));raise SystemExit(1)
        study.torch.set_num_threads(1)
        try:
            with study.threadpool_limits(limits=1):finish(config)
        except Exception:
            shared.write_json(output/'status.json',dict(status='failed',phase='audit_or_summary',traceback=traceback.format_exc()));raise


if __name__=='__main__':main()
