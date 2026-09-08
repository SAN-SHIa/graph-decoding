"""Run paired dG versus edge supervision on fixed synthetic graphs."""
import argparse
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import sys
import traceback

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))

import numpy as np
import scipy
import sklearn
import torch
import torch_geometric
from threadpoolctl import threadpool_limits

from geometry_task.protocol import (GraphInputs, coordinates, prepare_graph, fit_encoder,
                                    evaluate, array_hash)


def write_json(path, value):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n')
    tmp.replace(path)


def source_files():
    return sorted(ROOT.glob('*.py')) + [ROOT.parent/'downstream_task/models.py',
                                        ROOT.parent/'src/utils/datasets.py']


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--datasets', nargs='+', choices=['moon', 'circles', 'scurve2d', 'spiral', 'ring', 'wave'],
                   default=['moon', 'circles', 'scurve2d'])
    p.add_argument('--graphs', nargs='+', choices=['knn', 'eball'], default=['knn', 'eball'])
    p.add_argument('--seeds', nargs='+', type=int, default=[0, 1, 2])
    p.add_argument('--n', type=int, default=5000)
    p.add_argument('--k', type=int, default=900)
    p.add_argument('--percentile', type=float, default=5.0)
    p.add_argument('--factor', type=float, default=2.7)
    p.add_argument('--data-seed', type=int, default=0)
    p.add_argument('--split-seed', type=int, default=0)
    p.add_argument('--train-ratio', type=float, default=0.7)
    p.add_argument('--epochs', type=int, default=100)
    p.add_argument('--lr', type=float, default=0.002)
    p.add_argument('--max-edges', type=int, default=50000)
    p.add_argument('--threads', type=int, default=1)
    p.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--resume', action='store_true')
    args = p.parse_args()
    if not (args.n >= 20 and 0 < args.k < args.n and 0 < args.train_ratio < 1
            and args.epochs > 0 and args.threads > 0 and args.max_edges > 0
            and args.lr > 0 and 0 < args.percentile < 100 and args.factor > 0):
        p.error('Invalid size, graph, optimizer, or split settings')
    for key in ('datasets', 'graphs', 'seeds'):
        if len(getattr(args, key)) != len(set(getattr(args, key))):
            p.error(f'Duplicate {key}')
    if args.device == 'cuda' and not torch.cuda.is_available():
        p.error('CUDA unavailable')
    output = args.output.resolve()
    if not output.is_relative_to(ROOT/'outputs'):
        p.error('Output must be under geometry_task/outputs')
    if output.exists() and any(output.iterdir()) and not args.resume:
        p.error('Nonempty output; use --resume or a new directory')
    output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    hashes = {str(f.relative_to(ROOT.parent)): hashlib.sha256(f.read_bytes()).hexdigest()
              for f in source_files()}
    config = vars(args).copy()
    config.update(output=str(output), methods=['ours', 'sage', 'gat'], objectives=['dg', 'edge'],
                  dimension=2, source_sha256=hashes)
    identity = {k: v for k, v in config.items() if k not in ['output', 'resume', 'threads']}
    config['experiment_id'] = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    if (output/'config.json').exists():
        previous = json.loads((output/'config.json').read_text())
        if previous['experiment_id'] != config['experiment_id']:
            p.error('Resume settings/source do not match original experiment')
    else:
        write_json(output/'config.json', config)
        for source in source_files():
            destination = output/'source'/source.relative_to(ROOT.parent)
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, destination)
        write_json(output/'environment.json', dict(
            python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
            sklearn=sklearn.__version__, torch=torch.__version__, torch_geometric=torch_geometric.__version__,
            device=args.device, gpu=torch.cuda.get_device_name(0) if args.device=='cuda' else None,
            cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),
            cublas_workspace_config=os.environ.get('CUBLAS_WORKSPACE_CONFIG'),
            deterministic_algorithms=True, threads=args.threads, started_at=datetime.now().isoformat()))
    failures = []
    expected = len(args.datasets)*len(args.graphs)*len(args.seeds)*6
    completed = 0
    with threadpool_limits(limits=args.threads):
        for dataset in args.datasets:
            x = coordinates(dataset, args.n, args.data_seed)
            if args.k >= len(x):
                raise ValueError('k exceeds actual generated node count')
            for kind in args.graphs:
                folder = output/f'{dataset}_{kind}'
                folder.mkdir(exist_ok=True)
                data_path = folder/'data.npz'
                if data_path.exists():
                    with np.load(data_path) as z:
                        graph = GraphInputs(*(torch.from_numpy(z[key].copy()) for key in
                                              ['base', 'structural', 'edge_index', 'degree']))
                        train = z['train'].copy()
                        if array_hash(x) != array_hash(z['coordinates']):
                            raise ValueError('Coordinate cache changed')
                    meta = json.loads((folder/'data.json').read_text())
                    assert meta['graph_sha256'] == array_hash(graph.edge_index.numpy())
                    assert meta['inputs_sha256'] == array_hash(graph.base.numpy(), graph.structural.numpy())
                    assert meta['split_sha256'] == array_hash(train)
                else:
                    print(f'Preparing {dataset}/{kind}, n={len(x)}', flush=True)
                    graph, train, meta = prepare_graph(x, kind, args.k, args.percentile, args.factor,
                                                       args.split_seed, args.train_ratio, args.device)
                    np.savez_compressed(data_path, coordinates=x, train=train, test=~train,
                                        **{key: getattr(graph, key).numpy() for key in
                                           ['base', 'structural', 'edge_index', 'degree']})
                    write_json(folder/'data.json', meta)
                print(f'{dataset}/{kind}: {meta}', flush=True)
                for seed in args.seeds:
                    run_dir = folder/f'seed{seed}'
                    run_dir.mkdir(exist_ok=True)
                    for method in config['methods']:
                        pair_hash = None
                        for objective in config['objectives']:
                            stem = f'{method}_{objective}'
                            result_path = run_dir/f'{stem}.json'
                            if args.resume and result_path.exists():
                                r = json.loads(result_path.read_text())
                                assert r['experiment_id'] == config['experiment_id']
                                assert (run_dir/f'{stem}.npz').exists() and (run_dir/f'{stem}.pt').exists()
                                previous_hash = r['details']['initial_state_sha256']
                                if pair_hash is not None:
                                    assert pair_hash == previous_hash
                                pair_hash = previous_hash
                                completed += 1
                                continue
                            print(f'[{completed}/{expected}] {dataset}/{kind}/seed{seed}/{stem}', flush=True)
                            try:
                                supervision = (torch.from_numpy(np.flatnonzero(train)),
                                               torch.from_numpy(x[train].copy())) if objective=='dg' else None
                                embedding, state, details = fit_encoder(
                                    graph, method, objective, seed, args.epochs, args.lr,
                                    args.max_edges, args.device, coordinate_supervision=supervision)
                                if pair_hash is not None and pair_hash != details['initial_state_sha256']:
                                    raise AssertionError('Paired initial states differ')
                                pair_hash = details['initial_state_sha256']
                                metrics, alignment, rigid, similarity = evaluate(embedding, x, train)
                                torch.save(state, run_dir/f'{stem}.pt')
                                np.savez_compressed(run_dir/f'{stem}.npz', embedding=embedding,
                                                    rigid_aligned=rigid, similarity_aligned=similarity)
                                r = dict(experiment_id=config['experiment_id'], dataset=dataset,
                                         graph=kind, seed=seed, method=method, objective=objective,
                                         data=meta, details=details, metrics=metrics, alignment=alignment)
                                write_json(result_path, r)
                                completed += 1
                                print(f'  DONE test rigid MSE={metrics["test_rigid_mse"]:.6g}; '
                                      f'similarity NMSE={metrics["test_similarity_nmse"]:.6g}; '
                                      f'{details["training_seconds"]:.1f}s', flush=True)
                            except Exception:
                                failures.append(dict(dataset=dataset, graph=kind, seed=seed,
                                                     method=method, objective=objective,
                                                     traceback=traceback.format_exc()))
                                print(failures[-1]['traceback'], flush=True)
                            write_json(output/'progress.json', dict(completed=completed, expected=expected,
                                       failures=len(failures), updated_at=datetime.now().isoformat()))
                            write_json(output/'failures.json', failures)
    write_json(output/'failures.json', failures)
    from geometry_task.report import generate_report
    generate_report(output)
    write_json(output/'completion.json', dict(completed=completed, expected=expected,
               failures=len(failures), finished_at=datetime.now().isoformat()))
    if failures:
        raise SystemExit(f'{len(failures)} failed runs; inspect failures.json')
    print(f'Completed {completed}/{expected}. Report: {output}/REPORT.md', flush=True)


if __name__ == '__main__':
    main()
