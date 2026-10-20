"""Geometry-only anchor budget study with the existing model and features."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import shutil
import sys
import time
import traceback

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT.parent))
import logging
import numpy as np
import torch
from scipy.sparse.csgraph import connected_components
from threadpoolctl import threadpool_limits
from torch_geometric.data import Data
from geoand.evaluation.metrics import dG
from geoand.models.bc_skip import BCSkip
from geoand.runtime.env import seed_everything
from geoand.runtime import logging as rtlog
from geoand.training import data as tdata
from geoand.training.features import landmark_features

DATASET_K = dict(moon=900, circles=900, spiral=950, swissroll2d=670,
                scurve2d=730, clusters=770, grid=1280, ring=730,
                line=1080, wave=650, adult=558)

def write_json(path, value):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')
    temp.replace(path)

def initialize_worker(threads):
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    logging.basicConfig(level=logging.INFO)
    rtlog.logger = logging.getLogger('anchor_geometry')

def array_hash(*arrays):
    h = hashlib.sha256()
    for a in arrays:
        a = np.ascontiguousarray(a)
        h.update(str((a.shape, a.dtype.str)).encode())
        h.update(a.tobytes())
    return h.hexdigest()

def split_indices(n, original_train):
    train = original_train[:int(.6*n)].clone()
    val = original_train[int(.6*n):].clone()
    mask = torch.ones(n, dtype=torch.bool)
    mask[original_train] = False
    test = mask.nonzero().ravel()
    assert min(len(train),len(val),len(test)) > 0
    assert len(train)+len(val)+len(test) == n
    assert torch.unique(torch.cat((train,val,test))).numel() == n
    return dict(train=train,val=val,test=test)


def count_for(policy, n):
    value = math.isqrt(n) if policy == "sqrt" else int(policy)
    if value < 1:
        raise ValueError("Anchor count must be positive")
    return min(n, value)


def source_files():
    files = list(HERE.glob("*.py")) + [HERE / "PLAN.md", ROOT / "data/adult.data"]
    for package in ("data", "models", "training", "evaluation", "runtime"):
        files.extend((ROOT / package).rglob("*.py"))
    return sorted(set(files))


def digest_sources():
    h = hashlib.sha256()
    for path in source_files():
        h.update(str(path.relative_to(ROOT)).encode())
        h.update(path.read_bytes())
    return h.hexdigest()


def fit_geometry(x, fields, edges, positions, indices, seed, epochs, device):
    # Same model initialization, optimizer and updates as run_position_training.
    seed_everything(seed)
    model = BCSkip(positions.shape[1], output_dim=2).to(device)
    data = Data(x=fields.to(device), edge_index=edges.to(device), positions=positions.to(device))
    targets = torch.as_tensor(x, dtype=torch.float32, device=device)
    train = indices['train'].to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=.002)
    cuda = str(device).startswith('cuda')
    if cuda:
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    start, history = time.perf_counter(), []
    model.train()
    for epoch in range(epochs):
        rec = model(data)
        loss = dG(targets[train], rec[train])
        if not torch.isfinite(loss):
            raise FloatingPointError('Nonfinite dG loss')
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        history.append((epoch+1,float(loss.detach())))
    if cuda:
        torch.cuda.synchronize(device)
    elapsed = time.perf_counter()-start
    model.eval()
    with torch.no_grad():
        rec = model(data).cpu()
    assert torch.isfinite(rec).all()
    truth = torch.as_tensor(x,dtype=torch.float32)
    metrics = {k:float(dG(truth[indices[k]],rec[indices[k]])) for k in ('train','val')}
    stats = dict(training_seconds=elapsed, parameters=sum(p.numel() for p in model.parameters()),
                 peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(device) if cuda else None,
                 train_dG=metrics['train'],val_dG=metrics['val'])
    state = {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    return rec.numpy(),state,history,stats


def prepare(config,dataset,seed,folder):
    cache = folder/'prepared.pt'
    if cache.exists():
        prepared = torch.load(cache,map_location='cpu',weights_only=False)
        assert prepared['experiment_id'] == config['experiment_id']
        return prepared
    seed_everything(seed)
    x,original_train,distances,n = tdata.prepare_data(config['n'],dataset,.7)
    indices = split_indices(n,original_train)
    graph_cfg = dict(K=min(DATASET_K[dataset],n-1),knn_k_divisor=10.,eball_percentile=5.,eball_scaling_factor=2.7)
    graphs = {}
    for tag,function in (('EBALL',tdata.prepare_eball_features),('KNN',tdata.prepare_knn_features)):
        start = time.perf_counter()
        adjacency,edges,density = function(distances,n,graph_cfg)
        components = int(connected_components(adjacency,directed=False,return_labels=False))
        base = torch.tensor([int(tdata.calculate_average_degree(adjacency)),n],dtype=torch.float32).repeat(n,1)
        fields = torch.cat((base,density.cpu()),1)
        graphs[tag] = dict(edge_index=edges,fields=fields,components=components,
                           graph_sha256=array_hash(edges.numpy()),preprocessing_seconds=time.perf_counter()-start)
    prepared = dict(experiment_id=config['experiment_id'],x=x,n=n,indices=indices,graphs=graphs,
                    coordinates_sha256=array_hash(x),split_sha256=array_hash(*(indices[k].numpy() for k in ('train','val','test'))))
    torch.save(prepared,cache.with_suffix('.tmp'))
    cache.with_suffix('.tmp').replace(cache)
    return prepared


def run_group(config,dataset,seed):
    with threadpool_limits(limits=config['threads']):
        if digest_sources()!=config['source_sha256']:
            raise RuntimeError('Experiment source changed after launch')
        device=config['device']
        if device.startswith('cuda'):
            torch.cuda.set_device(device)
        folder=Path(config['output'])/dataset/f'seed{seed}'
        folder.mkdir(parents=True,exist_ok=True)
        prepared=prepare(config,dataset,seed,folder)
        n,indices=prepared['n'],prepared['indices']
        shared={k:prepared[k] for k in ('coordinates_sha256','split_sha256')}
        write_json(folder/'dataset.json',dict(dataset=dataset,seed=seed,nodes=n,**shared,
                   split_sizes={k:len(v) for k,v in indices.items()},sqrt_anchors=math.isqrt(n)))
        for tag,graph in prepared['graphs'].items():
            graph_dir=folder/tag
            graph_dir.mkdir(exist_ok=True)
            if graph['components']!=1:
                write_json(graph_dir/'unsupported.json',dict(experiment_id=config['experiment_id'],dataset=dataset,
                    seed=seed,graph=tag,components=graph['components'],reason='disconnected_graph'))
                print(f"UNSUPPORTED {dataset} seed={seed} {tag} components={graph['components']}",flush=True)
                continue
            largest=max(count_for(p,n) for p in config['policies'])
            feature_file=graph_dir/'positions.pt'
            if feature_file.exists():
                positions=torch.load(feature_file,map_location='cpu',weights_only=True)
                metadata=json.loads((graph_dir/'anchors.json').read_text())
            else:
                print(f'PREPROCESS {dataset} seed={seed} {tag} max_anchors={largest}',flush=True)
                positions,metadata=landmark_features(graph['edge_index'],n,largest,seed)
                write_json(graph_dir/'anchors.json',metadata)
                torch.save(positions,feature_file.with_suffix('.tmp'))
                feature_file.with_suffix('.tmp').replace(feature_file)
            for policy in config['policies']:
                target=graph_dir/policy
                target.mkdir(exist_ok=True)
                path=target/'result.json'
                if path.exists():
                    assert json.loads(path.read_text())['experiment_id']==config['experiment_id']
                    continue
                m=count_for(policy,n)
                selected=np.random.RandomState(seed).choice(n,m,replace=False)
                np.testing.assert_array_equal(selected,metadata['landmark_nodes'][:m])
                p=positions[:,:m].contiguous()
                print(f'START {dataset} seed={seed} {tag} policy={policy} m={m}',flush=True)
                rec,state,history,stats=fit_geometry(prepared['x'],graph['fields'],graph['edge_index'],p,indices,seed,config['epochs'],device)
                torch.save(state,target/'model.pt')
                np.savez_compressed(target/'predictions.npz',reconstruction=rec,anchor_nodes=selected)
                with (target/'history.csv').open('w',newline='') as handle:
                    writer=csv.writer(handle)
                    writer.writerow(['epoch','train_dG'])
                    writer.writerows(history)
                write_json(path,dict(experiment_id=config['experiment_id'],dataset=dataset,seed=seed,graph=tag,
                    policy=policy,anchors=m,nodes=n,epochs=config['epochs'],**shared,
                    graph_sha256=graph['graph_sha256'],positions_sha256=array_hash(p.numpy()),anchor_nodes=selected.tolist(),**stats))
                print(f"DONE {dataset} seed={seed} {tag} policy={policy} val_dG={stats['val_dG']:.8g} seconds={stats['training_seconds']:.1f}",flush=True)
                if device.startswith('cuda'):
                    torch.cuda.empty_cache()
        return dict(dataset=dataset,seed=seed,completed=True)


def summarize(config):
    output=Path(config['output'])
    rows,results,unsupported=[],[],[]
    for dataset in config['datasets']:
        prepared_by_seed = {seed: torch.load(output/dataset/f'seed{seed}'/'prepared.pt', map_location='cpu', weights_only=False) for seed in config['seeds']}
        for tag in ('EBALL','KNN'):
            excluded=[s for s in config['seeds'] if (output/dataset/f'seed{s}'/tag/'unsupported.json').exists()]
            if excluded:
                unsupported.append(dict(dataset=dataset,graph=tag,seeds=excluded))
                if len(excluded)!=len(config['seeds']):
                    raise RuntimeError('Mixed connectivity across seeds requires review')
                continue
            for policy in config['policies']:
                batch=[json.loads((output/dataset/f'seed{s}'/tag/policy/'result.json').read_text()) for s in config['seeds']]
                for r in batch:
                    assert r['experiment_id']==config['experiment_id']
                    assert r['anchors']==count_for(policy,r['nodes']) and r['epochs']==config['epochs']
                    prepared = prepared_by_seed[r['seed']]
                    assert r['graph_sha256'] == prepared['graphs'][tag]['graph_sha256']
                    assert r['split_sha256'] == prepared['split_sha256']
                    with np.load(output/dataset/f"seed{r['seed']}"/tag/policy/'predictions.npz') as saved:
                        rec = torch.from_numpy(saved['reconstruction'].copy())
                        np.testing.assert_array_equal(saved['anchor_nodes'], r['anchor_nodes'])
                    assert rec.shape == (r['nodes'], 2) and torch.isfinite(rec).all()
                    truth = torch.as_tensor(prepared['x'], dtype=torch.float32)
                    for part in ('train', 'val'):
                        idx = prepared['indices'][part]
                        np.testing.assert_allclose(float(dG(truth[idx], rec[idx])), r[part+'_dG'], rtol=1e-5, atol=1e-7)
                results.extend(batch)
                values=[r['val_dG'] for r in batch]
                rows.append(dict(dataset=dataset,graph=tag,policy=policy,anchors=batch[0]['anchors'],
                    val_dG_mean=float(np.mean(values)),val_dG_std=float(np.std(values,ddof=1)) if len(values)>1 else 0.,
                    training_seconds=float(np.mean([r['training_seconds'] for r in batch])),parameters=batch[0]['parameters']))
    for filename,values in (('validation_summary.csv',rows),('all_runs.csv',[{k:v for k,v in r.items() if k!='anchor_nodes'} for r in results])):
        with (output/filename).open('w',newline='') as handle:
            writer=csv.DictWriter(handle,fieldnames=list(values[0]))
            writer.writeheader()
            writer.writerows(values)
    baseline={(r['dataset'],r['graph']):r['val_dG_mean'] for r in rows if r['policy']=='500'}
    ranking=[]
    for policy in config['policies']:
        subset=[r for r in rows if r['policy']==policy]
        ratios=[max(r['val_dG_mean'],1e-12)/max(baseline[(r['dataset'],r['graph'])],1e-12) for r in subset]
        ranking.append(dict(policy=policy,relative_validation_geomean=float(np.exp(np.mean(np.log(ratios)))),
                            mean_anchors=float(np.mean([r['anchors'] for r in subset]))))
    best=min(r['relative_validation_geomean'] for r in ranking)
    eligible=[r for r in ranking if r['relative_validation_geomean']<=best*1.05]
    chosen=min(eligible,key=lambda r:(r['mean_anchors'],r['relative_validation_geomean']))
    write_json(output/'selection.json',dict(selected=chosen,ranking=ranking,uses_test=False,
        relative_tolerance=.05,unsupported=unsupported,completed_fits=len(results)))
    lines=['# GeoAnD geometry anchor sensitivity','',f"Completed {len(results)} fits; {config['epochs']} epochs; seeds {config['seeds']}.",
        'Train/validation/test approximately 60/10/30%; lower validation dG is better. Mean +/- sample standard deviation.','',
        '| Dataset | Graph | '+' | '.join(config['policies'])+' |','|---|---|'+'---:|'*len(config['policies'])]
    for dataset,tag in baseline:
        subset={r['policy']:r for r in rows if r['dataset']==dataset and r['graph']==tag}
        cells=[f"{subset[p]['val_dG_mean']:.5g} +/- {subset[p]['val_dG_std']:.2g}" for p in config['policies']]
        lines.append(f'| {dataset} | {tag} | '+' | '.join(cells)+' |')
    lines+=['','| Policy | Geometric mean validation dG / 500 | Mean actual anchors |','|---|---:|---:|']
    for r in ranking:
        lines.append(f"| {r['policy']} | {r['relative_validation_geomean']:.4f} | {r['mean_anchors']:.1f} |")
    lines+=['',f"Selected policy: **{chosen['policy']}**, smallest mean budget within 5% of the best macro validation score.",
            'This practical tolerance is not a significance test.','', 'Unsupported conditions: '+json.dumps(unsupported),'',
            'Test metrics below are computed only after selection.json is saved; no refit on validation nodes.','',
            '| Dataset | Graph | Selected-policy test dG |','|---|---|---:|']
    test_rows=[]
    for dataset,tag in baseline:
        values=[]
        for seed in config['seeds']:
            group=output/dataset/f'seed{seed}'
            prepared=torch.load(group/'prepared.pt',map_location='cpu',weights_only=False)
            with np.load(group/tag/chosen['policy']/'predictions.npz') as saved:
                rec=torch.from_numpy(saved['reconstruction'].copy())
            idx=prepared['indices']['test']
            score=float(dG(torch.as_tensor(prepared['x'],dtype=torch.float32)[idx],rec[idx]))
            values.append(score)
            test_rows.append(dict(dataset=dataset,graph=tag,seed=seed,policy=chosen['policy'],test_dG=score))
        std=float(np.std(values,ddof=1)) if len(values)>1 else 0.
        lines.append(f'| {dataset} | {tag} | {np.mean(values):.5g} +/- {std:.2g} |')
    write_json(output/'selected_test.json',test_rows)
    lines+=['','Limitations: m changes projection capacity and initialization RNG. Seeds may change graph/split as well as anchors. Training uses 60%, so compare against the same-batch 500 baseline. Shared maximum-budget preprocessing is reused; GPU timing is descriptive. sqrt uses actual N rounded down.']
    (output/'REPORT.md').write_text('\n'.join(lines)+'\n')
    write_json(output/'status.json',dict(status='complete',completed_fits=len(results),unsupported=unsupported,selected=chosen))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--datasets", nargs="+", choices=list(DATASET_K), default=list(DATASET_K))
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--policies", nargs="+", default=["32", "64", "128", "256", "500", "1000", "sqrt"])
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--device", default="cuda:2")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--n", type=int, default=5000)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if min(args.epochs,args.workers,args.threads)<1 or args.n<20 or "500" not in args.policies:
        parser.error("Need positive settings, n>=20 and 500 baseline")
    for key in ("datasets", "seeds", "policies"):
        if len(getattr(args,key)) != len(set(getattr(args,key))):
            parser.error("Duplicate "+key)
    for policy in args.policies:
        count_for(policy, 100)
    output = args.output.resolve()
    if not output.is_relative_to(ROOT / "outputs") or output == ROOT / "outputs":
        parser.error("Use a dedicated geoand/outputs directory")
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        config = dict(datasets=args.datasets, seeds=args.seeds, policies=args.policies,
            epochs=args.epochs, device=args.device, workers=args.workers, split_rule="original_seeded_70_to_60_train_10_val",
            lr=.002, tolerance=.05, n=args.n, threads=args.threads, source_sha256=digest_sources(), output=str(output))
        identity = {k:v for k,v in config.items() if k not in ("output", "workers")}
        config["experiment_id"] = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
        manifest = output / "config.json"
        if manifest.exists():
            if not args.resume or json.loads(manifest.read_text())["experiment_id"] != config["experiment_id"]:
                parser.error("Existing output needs --resume and matching identity")
        write_json(manifest, config)
        for path in source_files():
            dest = output / "source" / path.relative_to(ROOT)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, dest)
        write_json(output / "environment.json", dict(python=sys.version, numpy=np.__version__,
            torch=torch.__version__, device=args.device, gpu=torch.cuda.get_device_name(args.device) if args.device.startswith("cuda") else None,
            started_utc=datetime.now(timezone.utc).isoformat(), pid=os.getpid()))
        write_json(output / "status.json", dict(status="running", requested_fits=2*len(args.datasets)*len(args.seeds)*len(args.policies)))
        failures = []
        finished_groups = 0
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=mp.get_context("spawn"),
                                 initializer=initialize_worker, initargs=(args.threads,)) as pool:
            futures = {pool.submit(run_group, config, d, s): (d,s) for d in args.datasets for s in args.seeds}
            for future in as_completed(futures):
                try:
                    print(future.result(), flush=True)
                    finished_groups += 1
                    completed = sum(1 for _ in output.glob('*/*/*/*/result.json'))
                    skipped_graphs = sum(1 for _ in output.glob('*/*/*/unsupported.json'))
                    write_json(output / "progress.json", dict(finished_groups=finished_groups,
                        total_groups=len(args.datasets)*len(args.seeds), completed_fits=completed,
                        unsupported_fits=skipped_graphs*len(args.policies), failures=len(failures)))
                except Exception:
                    failure = dict(job=futures[future], traceback=traceback.format_exc())
                    failures.append(failure)
                    print(failure, flush=True)
        if failures:
            write_json(output / "status.json", dict(status="failed", failures=failures))
            raise SystemExit(1)
        try:
            summarize(config)
        except Exception:
            write_json(output / "status.json", dict(status="failed", phase="summary_or_audit", traceback=traceback.format_exc()))
            raise


if __name__ == "__main__":
    main()
