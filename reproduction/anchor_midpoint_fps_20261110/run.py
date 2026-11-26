"""Paired Random/FPS/Midpoint-FPS coverage and geometry recovery experiment."""
import os
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '1'
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
import fcntl
import hashlib
import importlib.util
import json
import multiprocessing as mp
from pathlib import Path
import shutil
import sys
import time
import traceback

import numpy as np
import torch
from threadpoolctl import threadpool_limits
import core

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
spec = importlib.util.spec_from_file_location('previous_geometry_fps', HERE.parent / 'anchor_fps_geometry_20261028/run.py')
base = importlib.util.module_from_spec(spec); spec.loader.exec_module(base)
DATASETS = [d for d in base.DATASETS if d != 'clusters']
BUDGETS = [8, 16, 32, 64, 500]


def sources():
    return sorted(set(list(HERE.glob('*.py')) + list(HERE.glob('*.cpp')) + [HERE/'PLAN.md'] + base.sources()))


def source_hash():
    h = hashlib.sha256()
    for p in sources():
        h.update(str(p.relative_to(REPO)).encode()); h.update(p.read_bytes())
    return h.hexdigest()


def replay(prepared, graph, pos, state, rec, metrics, device):
    model = base.BCSkip(pos.shape[1], output_dim=2).to(device)
    model.load_state_dict(state); model.eval()
    data = base.Data(x=graph['fields'].to(device), edge_index=graph['edge_index'].to(device),
                     positions=torch.from_numpy(pos).to(device))
    with torch.no_grad():
        reproduced = model(data).cpu().numpy()
    np.testing.assert_allclose(reproduced, rec, rtol=1e-4, atol=1e-5)
    for part, idx in prepared['indices'].items():
        value = base.numpy_dg(np.asarray(prepared['x'], dtype=np.float32)[idx.numpy()], rec[idx.numpy()])
        np.testing.assert_allclose(value, metrics[part+'_dG'], rtol=1e-4, atol=1e-7)
    return float(np.abs(reproduced-rec).max())


def run_group(config, dataset, seed, device):
    assert source_hash() == config['source_sha256']
    prepared, provenance = base.load_prepared(config, dataset, seed)
    group = Path(config['output']) / dataset / f'seed{seed}'
    group.mkdir(parents=True, exist_ok=True)
    base.write_json(group/'inputs_reference.json', dict(**provenance,
        coordinates_sha256=prepared['coordinates_sha256'], split_sha256=prepared['split_sha256'],
        split_sizes={k: len(v) for k, v in prepared['indices'].items()}))
    for tag, graph in prepared['graphs'].items():
        if graph['components'] != 1:
            raise ValueError(f'Unexpected disconnected valid graph: {dataset} {tag}')
        a = base.fast.symmetric_adjacency(graph['edge_index'], prepared['n'])
        m = config['landmarks']
        init = base.initial_hash(seed, m)
        for policy in core.POLICIES:
            folder = group / tag / policy
            folder.mkdir(parents=True, exist_ok=True)
            if (folder/'result.json').exists():
                r = json.loads((folder/'result.json').read_text())
                assert config['resume'] and r['experiment_id'] == config['experiment_id'] and r['audit']['passed']
                for name, digest in r['artifacts'].items():
                    assert base.sha(folder/name) == digest
                continue
            if shutil.disk_usage(REPO).free < 2*1024**3:
                raise RuntimeError('Disk reserve below 2 GiB')
            print(f'START {dataset} seed={seed} {tag} {policy}', flush=True)
            started = time.perf_counter()
            ids, hops = core.select(a, m, seed, policy)
            trace = core.verify_trace(a, ids, hops, seed, policy)
            # Independently recompute ALL distances on GPU, not just a sample.
            checked = base.independent_gpu_hops(a, ids, device)
            np.testing.assert_array_equal(checked, hops)
            if policy in ('random', 'fps'):
                old_ids, old_hops = base.fast.compute(a, seed, m, policy)
                np.testing.assert_array_equal(old_ids, ids)
                np.testing.assert_array_equal(old_hops, hops)
            rows = []
            for budget in config['budgets']:
                cov = core.coverage(a, ids[:budget], hops[:, :budget])
                rows.append(dict(dataset=dataset, seed=seed, graph=tag, policy=policy, budget=budget,
                    **cov, moved=sum(t['retreat'] > 0 for t in trace[:budget]),
                    moved_fraction=sum(t['retreat'] > 0 for t in trace[:budget])/max(budget-1, 1)))
            ordered_ids, ordered_hops = core.canonical(ids, hops, seed)
            pos = core.positions(ordered_hops)
            if policy == 'random':
                old, _ = base.landmark_features(graph['edge_index'], prepared['n'], m, seed)
                np.testing.assert_array_equal(old.numpy(), pos)
            prep_seconds = time.perf_counter()-started
            np.savez_compressed(folder/'positions.npz', positions=pos, raw_hops=ordered_hops,
                anchor_nodes=ordered_ids, selection_nodes=ids)
            base.write_json(folder/'selection_trace.json', trace)
            base.write_json(folder/'coverage.json', rows)
            rec, state, history, stats = base.study.fit_geometry(prepared['x'], graph['fields'],
                graph['edge_index'], torch.from_numpy(pos), prepared['indices'], seed, config['epochs'], device)
            metrics = base.evaluate(prepared['x'], rec, prepared['indices'])
            replay_error = replay(prepared, graph, pos, state, rec, metrics, device)
            assert len(history) == config['epochs'] and np.isfinite([v for _, v in history]).all()
            torch.save(state, folder/'model.pt')
            np.savez_compressed(folder/'predictions.npz', reconstruction=rec)
            base.write_csv(folder/'history.csv', [dict(epoch=e, train_dG=v) for e, v in history])
            names = ['positions.npz', 'selection_trace.json', 'coverage.json', 'model.pt', 'predictions.npz', 'history.csv']
            result = dict(experiment_id=config['experiment_id'], dataset=dataset, seed=seed, graph=tag,
                policy=policy, landmarks=m, nodes=prepared['n'], epochs=config['epochs'], lr=.002, device=device,
                initial_weights_sha256=init, position_sha256=hashlib.sha256(pos.tobytes()).hexdigest(),
                input_reference_sha256=provenance['sha256'], graph_sha256=graph['graph_sha256'],
                fields_sha256=base.study.array_hash(graph['fields'].numpy()),
                split_sha256=prepared['split_sha256'], coordinates_sha256=prepared['coordinates_sha256'],
                column_order='seeded_full_permutation_priority', metrics=metrics, stats=stats,
                preprocessing_including_audit_seconds=prep_seconds,
                audit=dict(passed=True, full_hops='independent_GPU_BFS', trace_verified=True,
                           coverage='independent_multisource_dijkstra', numpy_dG=True,
                           checkpoint_max_abs_error=replay_error),
                artifacts={name: base.sha(folder/name) for name in names})
            base.write_json(folder/'result.json', result)
            print(f"DONE {dataset} seed={seed} {tag} {policy} test_dG={metrics['test_dG']:.7g} train_s={stats['training_seconds']:.1f}", flush=True)
            del pos, hops, ordered_hops, checked, state, rec
            torch.cuda.empty_cache()
    assert source_hash() == config['source_sha256']


def worker(config, jobs, gpu):
    base.study.initialize_worker(1)
    device = f'cuda:{gpu}'; torch.cuda.set_device(device)
    failures = []
    with threadpool_limits(limits=1):
        for dataset, seed in jobs:
            try:
                run_group(config, dataset, seed, device)
            except Exception:
                failures.append(dict(dataset=dataset, seed=seed, traceback=traceback.format_exc()))
                print(failures[-1]['traceback'], flush=True)
    return failures


def summarize(config):
    output = Path(config['output']); results = []; coverage = []
    for d in config['datasets']:
        for s in config['seeds']:
            for tag in ('EBALL', 'KNN'):
                for policy in core.POLICIES:
                    folder = output/d/f'seed{s}'/tag/policy
                    if not (folder/'result.json').exists(): continue
                    r = json.loads((folder/'result.json').read_text())
                    assert r['experiment_id'] == config['experiment_id'] and r['audit']['passed']
                    results.append(r)
                    coverage.extend(json.loads((folder/'coverage.json').read_text()))
    expected = len(config['datasets'])*len(config['seeds'])*2*3
    base.write_json(output/'progress.json', dict(completed=len(results), expected=expected))
    if not results: return 0, expected
    rows = [dict(dataset=r['dataset'], seed=r['seed'], graph=r['graph'], policy=r['policy'],
                 **r['metrics'], training_seconds=r['stats']['training_seconds']) for r in results]
    base.write_csv(output/'per_seed.csv', rows); base.write_csv(output/'coverage.csv', coverage)
    summary = []; paired = []; aggregates = {}
    lines = ['# Random / FPS / Midpoint FPS', '', f'Completed: {len(results)}/{expected} audited fits.', '',
             '500 anchors; 100 epochs; Adam .002; previous FPS 60/10/30 split; shared seeded column order.',
             'This is a new paired comparison; old selection-order baseline numbers are not substituted.', '',
             '## Test dG (mean ± sample SD, ×10⁻³)', '',
             '| Dataset | Graph | n per policy | Random | FPS | Midpoint | Midpoint/FPS |',
             '|---|---|---:|---:|---:|---:|---:|']
    ratios = {baseline: [] for baseline in ('random', 'fps')}
    for d in config['datasets']:
        for tag in ('EBALL', 'KNN'):
            group = {}
            for policy in core.POLICIES:
                sub = [r for r in rows if r['dataset'] == d and r['graph'] == tag and r['policy'] == policy]
                if not sub: continue
                row = dict(dataset=d, graph=tag, policy=policy, n=len(sub))
                for metric in ('train_dG', 'val_dG', 'test_dG', 'test_train_rotation_error'):
                    values = [r[metric] for r in sub]
                    row[metric+'_mean'] = float(np.mean(values))
                    row[metric+'_std'] = float(np.std(values, ddof=1)) if len(values) > 1 else None
                summary.append(row); group[policy] = row
            if len(group) == 3 and all(r['n'] == len(config['seeds']) for r in group.values()):
                def fmt(p):
                    r = group[p]; sd = r['test_dG_std']
                    return f"{r['test_dG_mean']*1000:.4g}" + (f" ± {sd*1000:.3g}" if sd is not None else '')
                ratio = group['midpoint']['test_dG_mean']/group['fps']['test_dG_mean']
                lines.append(f"| {d} | {tag} | {len(config['seeds'])} | {fmt('random')} | {fmt('fps')} | {fmt('midpoint')} | {ratio:.4f} |")
                for baseline in ratios:
                    ratios[baseline].append(group['midpoint']['test_dG_mean']/group[baseline]['test_dG_mean'])
            for seed in config['seeds']:
                pair = {r['policy']: r for r in rows if r['dataset'] == d and r['seed'] == seed and r['graph'] == tag}
                if len(pair) != 3: continue
                for baseline in ('random', 'fps'):
                    row = dict(dataset=d, graph=tag, seed=seed, baseline=baseline)
                    for metric in ('val_dG', 'test_dG', 'test_train_rotation_error'):
                        row[metric+'_delta'] = pair['midpoint'][metric]-pair[baseline][metric]
                        row[metric+'_ratio'] = pair['midpoint'][metric]/pair[baseline][metric]
                    paired.append(row)
    for baseline, values in ratios.items():
        if values:
            aggregates[baseline] = dict(conditions=len(values), midpoint_better=sum(v < 1 for v in values),
                                       test_dG_geomean_ratio=float(np.exp(np.mean(np.log(values)))))
    base.write_csv(output/'summary.csv', summary); base.write_csv(output/'paired_deltas.csv', paired)
    base.write_json(output/'aggregate.json', aggregates)
    lines += ['', '## Coverage (equally weighted graph/seed conditions)', '',
              '| Budget | Policy | n | Mean max hops | Mean nearest hops | Within 1 hop | Moved fraction |',
              '|---:|---|---:|---:|---:|---:|---:|']
    cov_summary = []
    for budget in config['budgets']:
        for policy in core.POLICIES:
            sub = [r for r in coverage if r['budget'] == budget and r['policy'] == policy]
            if not sub: continue
            r = dict(budget=budget, policy=policy, n=len(sub),
                     **{k: float(np.mean([v[k] for v in sub])) for k in ('max_hops', 'mean_hops', 'p95_hops', 'within_1', 'moved_fraction')})
            cov_summary.append(r)
            lines.append(f"| {budget} | {policy} | {len(sub)} | {r['max_hops']:.4f} | {r['mean_hops']:.6f} | {r['within_1']:.2%} | {r['moved_fraction']:.2%} |")
    base.write_csv(output/'coverage_summary.csv', cov_summary)
    lines += ['', '## Aggregate midpoint / baseline test-dG ratios', '', '```json', json.dumps(aggregates, indent=2), '```', '',
              'Coverage improvement does not imply lower reconstruction error. Three seeds do not establish significance.',
              'Only 500-anchor reconstruction is trained; smaller-budget results above concern coverage alone.', '']
    (output/'REPORT.md').write_text('\n'.join(lines))
    return len(results), expected


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--reference', type=Path, default=REPO/'task/geoand/outputs/anchor_count_geometry_20261015')
    p.add_argument('--datasets', nargs='+', choices=DATASETS, default=DATASETS)
    p.add_argument('--seeds', nargs='+', type=int, default=[0, 1, 2])
    p.add_argument('--gpus', nargs='+', type=int, default=[0, 1])
    p.add_argument('--epochs', type=int, default=100)
    p.add_argument('--landmarks', type=int, default=500)
    p.add_argument('--smoke', action='store_true')
    p.add_argument('--resume', action='store_true')
    p.add_argument('--report-only', action='store_true')
    args = p.parse_args(); output = args.output.resolve()
    if args.report_only:
        print(summarize(json.loads((output/'config.json').read_text()))); return
    if not output.is_relative_to(REPO/'task/geoand/outputs') or output == REPO/'task/geoand/outputs':
        p.error('Use a dedicated geometry outputs directory')
    if not args.smoke and (args.epochs != 100 or args.landmarks != 500):
        p.error('Formal protocol: 100 epochs, 500 anchors')
    for key in ('datasets', 'seeds', 'gpus'):
        if len(set(getattr(args, key))) != len(getattr(args, key)): p.error('Duplicate '+key)
    if args.epochs < 1 or args.landmarks < 1: p.error('Positive epochs and landmarks required')
    output.mkdir(parents=True, exist_ok=True)
    with (output/'.run.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        config = vars(args).copy()
        config.update(output=str(output), reference=str(args.reference.resolve()),
                      budgets=sorted(set([b for b in BUDGETS if b <= args.landmarks]+[args.landmarks])),
                      source_sha256=source_hash(), protocol='midpoint_fps_v1')
        identity = {k: v for k, v in config.items() if k not in ('output', 'resume', 'report_only')}
        config['experiment_id'] = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
        if (output/'config.json').exists():
            if not args.resume or json.loads((output/'config.json').read_text())['experiment_id'] != config['experiment_id']:
                p.error('Existing or incompatible output; use identical-config resume')
        base.write_json(output/'config.json', config)
        for source in sources():
            target = output/'source'/source.relative_to(REPO)
            target.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(source, target)
        base.write_json(output/'environment.json', dict(python=sys.version, torch=torch.__version__, numpy=np.__version__,
            binary_sha256=base.sha(core.binary()), gpus={g: torch.cuda.get_device_name(g) for g in args.gpus}))
        jobs = [(d, s) for d in args.datasets for s in args.seeds]
        failures = []
        with ProcessPoolExecutor(max_workers=len(args.gpus), mp_context=mp.get_context('spawn')) as pool:
            futures = [pool.submit(worker, config, jobs[i::len(args.gpus)], g) for i, g in enumerate(args.gpus) if jobs[i::len(args.gpus)]]
            for future in as_completed(futures):
                try: failures.extend(future.result())
                except Exception: failures.append(dict(traceback=traceback.format_exc()))
                base.write_json(output/'failures.json', failures); summarize(config)
        completed, expected = summarize(config)
        passed = completed == expected and not failures and source_hash() == config['source_sha256']
        # Verify saved artifacts after all workers finish, plus paired identities.
        groups = {}
        for path in output.glob('*/seed*/*/*/result.json'):
            r = json.loads(path.read_text())
            for name, digest in r['artifacts'].items(): assert base.sha(path.parent/name) == digest
            key = (r['dataset'], r['seed'], r['graph'])
            identity = tuple(r[k] for k in ('initial_weights_sha256', 'graph_sha256', 'fields_sha256', 'coordinates_sha256', 'split_sha256'))
            if key in groups: assert groups[key] == identity
            groups[key] = identity
        base.write_json(output/'completion.json', dict(completed=completed, expected=expected, audit_passed=passed,
            failure_count=len(failures), smoke=args.smoke, finished_utc=datetime.now(timezone.utc).isoformat()))
        if not passed: raise SystemExit('Incomplete; see failures.json')
        print(f'COMPLETE {completed}/{expected}; audited', flush=True)


if __name__ == '__main__':
    main()
