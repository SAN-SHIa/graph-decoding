"""Seven-dataset paired EDC/ALL13 training using the original edge-BCE fit."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
import csv
import fcntl
import hashlib
import importlib.util
import json
import multiprocessing as mp
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import numpy as np
import torch
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
sys.path.insert(0, str(HERE))
from features import prepare, CHANNELS, sha, array_hash, write
sys.path.insert(0, str(PROJECT / 'reproduction/local_structure_all_20261109'))
from encoders import Downstream13, SkipLandmarkEncoder, shared_state
from data import load_graph
from edge_bce_tuning import core
from models.improvements import landmark_positions
from evaluation.probes import linear_probes, scores

OUTPUTS = PROJECT / 'task/downstream_task/outputs'
DEFAULT = OUTPUTS / 'local_structure_all7_20261110'
FEATURES = OUTPUTS / 'local_structure_all7_features_v2_20261110'
DATASETS = ('Cora', 'CiteSeer', 'PubMed', 'Photo', 'Computers', 'CS', 'Physics')
VARIANTS = ('EDC', 'ALL13')


def now():
    return datetime.now(timezone.utc).isoformat()


def state_hash(state):
    h = hashlib.sha256()
    for key, value in sorted(state.items()):
        value = value.detach().cpu().contiguous().numpy()
        h.update(key.encode()); h.update(str((value.shape, value.dtype.str)).encode()); h.update(value.tobytes())
    return h.hexdigest()


def construct(variant):
    return (SkipLandmarkEncoder if variant == 'EDC' else Downstream13)(500)


def sources():
    files = set(HERE.glob('*.py')) | {HERE / 'metrics.cpp', HERE / 'metrics_legacy.cpp', HERE / 'PLAN.md',
        PROJECT / 'reproduction/local_structure_all_20261109/encoders.py',
        PROJECT / 'task/geoand/models/bc_skip.py', Path(core.__file__)}
    for package in ('data', 'models', 'training', 'evaluation', 'runtime'):
        files.update((PROJECT / 'task/downstream_task' / package).rglob('*.py'))
    return sorted(files)


def historical(dataset, seed, graph, labels, masks):
    batch = 'extension7_final_20261103' if dataset in ('Computers', 'CS', 'Physics') else 'pgnn_bce400_20260920'
    folder = OUTPUTS / batch / dataset / f'seed{seed}'
    with np.load(folder / 'evaluation_split.npz') as data:
        np.testing.assert_array_equal(data['labels'], labels.numpy())
        for key, value in masks.items():
            np.testing.assert_array_equal(data[key], value.numpy())
    meta = json.loads((folder / 'dataset.json').read_text())
    result_path = folder / 'edge_lr004_e400.json'
    result = json.loads(result_path.read_text())
    current = load_graph(dataset, 0)[3]
    assert meta['graph_sha256'] == current['graph_sha256'] == result['graph_sha256']
    assert result['details']['lr'] == .004 and result['details']['epochs'] == 400
    assert not result['original_attributes_used'] and result['dimension'] == 8
    payload = folder / 'edge_lr004_e400_embeddings.npz'
    with np.load(payload) as data:
        embedding = data['embedding'].copy()
        assert embedding.shape == (graph.num_nodes, 8) and np.isfinite(embedding).all()
        for probe in ('author', 'tuned'):
            prediction = data[probe + '_predictions']
            for split in ('val', 'test'):
                mask = masks[split].numpy()
                assert scores(labels.numpy()[mask], prediction[mask]) == result['probes'][probe][split]
    return dict(result=str(result_path), result_sha256=sha(result_path), embeddings=str(payload),
        embeddings_sha256=sha(payload), split=str(folder / 'evaluation_split.npz'),
        split_sha256=sha(folder / 'evaluation_split.npz'), probes=result['probes'], prediction_recomputed=True)


def verify_saved(folder, result, graph, labels, masks, positions, structural, device):
    assert sha(folder / 'model.pt') == result['checkpoint_sha256']
    assert sha(folder / 'embeddings.npz') == result['payload_sha256']
    state = torch.load(folder / 'model.pt', map_location='cpu', weights_only=True)
    assert all(torch.isfinite(v).all() for v in state.values())
    model = construct(result['variant']).to(device)
    model.load_state_dict({k.removeprefix('encoder.'): v for k, v in state.items()}); model.eval()
    graph.structural = torch.from_numpy(structural.copy())
    with torch.no_grad():
        replay = model(graph.to(device), positions.to(device)).cpu().numpy()
    with np.load(folder / 'embeddings.npz') as data:
        np.testing.assert_allclose(data['embedding'], replay, rtol=1e-5, atol=1e-6)
        probes, predictions = linear_probes(data['embedding'].copy(), labels, masks)
        assert probes == result['probes']
        for key, prediction in predictions.items():
            np.testing.assert_array_equal(prediction, data[key])
    with (folder / 'history.csv').open() as handle:
        history = list(csv.DictReader(handle))
    assert len(history) == result['epochs']
    assert np.isfinite([float(row['loss']) for row in history]).all()
    assert array_hash(structural) == result['structural_sha256']
    assert array_hash(positions.numpy()) == result['positions_sha256']
    return dict(passed=True, checkpoint_forward_replayed=True, full_probe_replayed=True,
                checkpoint_sha256=result['checkpoint_sha256'], payload_sha256=result['payload_sha256'])


def dataset_worker(config, dataset, device):
    for path, digest in config['source_hashes'].items():
        assert sha(PROJECT / path) == digest, path
    graph, labels, masks, matrix, meta = prepare(dataset, config['features'])
    graph_meta = load_graph(dataset, 0)[3]
    parent = Path(config['output']) / dataset; parent.mkdir(parents=True, exist_ok=True)
    write(parent / 'dataset.json', graph_meta)
    write(parent / 'feature_reference.json', dict(path=str(Path(config['features']) / dataset / 'features.npz'),
          **meta))
    np.savez_compressed(parent / 'evaluation_split.npz', labels=labels.numpy(), **{k: v.numpy() for k, v in masks.items()})
    for seed in config['seeds']:
        graph.structural = torch.from_numpy(matrix[:, :3].copy())
        folder = parent / f'seed{seed}'; folder.mkdir(exist_ok=True)
        positions, position_meta = landmark_positions(graph, seed, 500)
        anchors = np.asarray(position_meta['landmark_nodes'])
        np.testing.assert_array_equal(anchors, np.random.RandomState(seed).choice(graph.num_nodes, 500, replace=False))
        np.savez_compressed(folder / 'positions.npz', positions=positions.numpy(), anchor_nodes=anchors)
        write(folder / 'positions.json', position_meta)
        if seed < 3:
            old = historical(dataset, seed, graph, labels, masks)
            original = json.loads(Path(old['result']).read_text())
            old_positions = original['details']['positions']
            np.testing.assert_array_equal(old_positions['landmark_nodes'], anchors)
            assert old_positions['position_sha256'] == position_meta['position_sha256']
            write(folder / 'historical.json', old)
        pair = []
        for variant in VARIANTS:
            structural = matrix[:, :3].copy() if variant == 'EDC' else matrix.copy()
            graph.structural = torch.from_numpy(structural)
            dest = folder / variant; dest.mkdir(exist_ok=True)
            result_path = dest / 'result.json'
            if result_path.exists():
                result = json.loads(result_path.read_text())
                assert result['experiment_id'] == config['experiment_id']
                write(dest / 'audit.json', verify_saved(dest, result, graph, labels, masks, positions, structural, device))
                pair.append(result); continue
            assert shutil.disk_usage(PROJECT).free > 5 * 1024**3
            seen = {}
            def factory(*args, **kwargs):
                model = construct(variant)
                seen.update(initial_state_sha256=state_hash(model.state_dict()),
                    shared_initial_sha256=state_hash(shared_state(model.state_dict())))
                return model
            def emit(epoch, embedding, details, state):
                probes, predictions = linear_probes(embedding, labels, masks)
                torch.save(state, dest / 'model.pt')
                np.savez_compressed(dest / 'embeddings.npz', embedding=embedding, **predictions)
                with (dest / 'history.csv').open('w', newline='') as handle:
                    writer = csv.DictWriter(handle, fieldnames=list(details['history'][0]))
                    writer.writeheader(); writer.writerows(details['history'])
                captured.update(epochs=epoch, probes=probes,
                    details={k: v for k, v in details.items() if k != 'history'}, **seen)
            print(f'START {dataset} seed{seed} {variant} {device}', flush=True)
            started = time.perf_counter(); captured = {}
            original_factory = core.make_encoder; core.make_encoder = factory
            try:
                core.fit('edge_lr004', graph, positions, seed, [config['epochs']], device, emit, 400)
            finally:
                core.make_encoder = original_factory
            result = dict(**captured, dataset=dataset, seed=seed, variant=variant, device=device,
                experiment_id=config['experiment_id'], channels=3 if variant == 'EDC' else 13,
                graph_sha256=meta['graph_sha256'], split_sha256=meta['split_sha256'],
                structural_sha256=array_hash(structural), positions_sha256=array_hash(positions.numpy()),
                anchors=500, checkpoint_sha256=sha(dest / 'model.pt'), payload_sha256=sha(dest / 'embeddings.npz'),
                selection_uses_test=False)
            write(dest / 'audit.json', verify_saved(dest, result, graph, labels, masks, positions, structural, device))
            result['fit_probe_audit_seconds'] = time.perf_counter() - started
            if variant == 'EDC' and seed < 3 and not config['smoke']:
                with np.load(old['embeddings']) as data, np.load(dest / 'embeddings.npz') as fresh:
                    result['historical_embedding_max_error'] = float(np.abs(data['embedding']-fresh['embedding']).max())
                    result['historical_predictions_identical'] = bool(np.array_equal(data['tuned_predictions'], fresh['tuned_predictions']))
            write(result_path, result); pair.append(result)
            torch.cuda.empty_cache()
            print(f'DONE {dataset} seed{seed} {variant} val={result["probes"]["tuned"]["val"]["accuracy"]:.6f} test={result["probes"]["tuned"]["test"]["accuracy"]:.6f}', flush=True)
            write(Path(config['output']) / f'progress_gpu{device.split(":")[-1]}.json',
                dict(updated_utc=now(), latest=dict(dataset=dataset, seed=seed, variant=variant),
                     total_completed=len(list(Path(config['output']).glob('*/seed*/*/result.json'))), expected=config['expected']))
        assert pair[0]['shared_initial_sha256'] == pair[1]['shared_initial_sha256']
        assert pair[1]['details']['trainable_parameters'] - pair[0]['details']['trainable_parameters'] == 5120
        write(folder / 'pair_audit.json', dict(passed=True, shared_initialization=True,
            graph_split_anchors_identical=True, shared_initial_sha256=pair[0]['shared_initial_sha256']))


def worker(config, datasets, gpu):
    torch.set_num_threads(1); torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True); torch.cuda.set_device(gpu)
    with threadpool_limits(limits=1):
        for dataset in datasets:
            try:
                dataset_worker(config, dataset, f'cuda:{gpu}')
            except Exception:
                write(Path(config['output']) / f'failure_gpu{gpu}.json',
                    dict(dataset=dataset, failed_utc=now(), traceback=traceback.format_exc()))
                raise
    return dict(gpu=gpu, datasets=datasets, completed=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=DEFAULT)
    parser.add_argument('--features', type=Path, default=FEATURES)
    parser.add_argument('--gpus', nargs=2, type=int, default=[0, 1])
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--detach', action='store_true')
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    output = args.output.resolve(); output.mkdir(parents=True, exist_ok=True)
    if args.detach:
        env = dict(os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1',
                   PYTHONDONTWRITEBYTECODE='1', CUBLAS_WORKSPACE_CONFIG=':4096:8')
        with (output / 'run.log').open('a') as log:
            child = subprocess.Popen([sys.executable, '-B', '-u', str(HERE / 'run.py'),
                *[arg for arg in sys.argv[1:] if arg != '--detach']], cwd=PROJECT,
                stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, env=env, start_new_session=True)
        write(output / 'launch.json', dict(pid=child.pid, started_utc=now(), log=str(output / 'run.log')))
        print(json.dumps(dict(pid=child.pid, output=str(output)))); return
    config = dict(datasets=DATASETS, variants=VARIANTS, channels=CHANNELS,
        seeds=[0] if args.smoke else list(range(5)), epochs=2 if args.smoke else 400,
        smoke=args.smoke, expected=14 if args.smoke else 70, anchors=500, split_seed=0,
        source_hashes={str(p.relative_to(PROJECT)): sha(p) for p in sources()})
    config['experiment_id'] = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    config.update(output=str(output), features=str(args.features.resolve()), gpus=args.gpus)
    with (output / '.run.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (output / 'config.json').exists():
            assert args.resume and json.loads((output / 'config.json').read_text())['experiment_id'] == config['experiment_id']
        # Preflight all features before submitting concurrent training workers.
        for dataset in DATASETS:
            assert (args.features / dataset / 'features.json').exists(), f'Features not ready: {dataset}'
        write(output / 'config.json', config)
        for path, digest in config['source_hashes'].items():
            target = output / 'source' / path; target.parent.mkdir(parents=True, exist_ok=True)
            if not target.exists(): shutil.copy2(PROJECT / path, target)
            assert sha(target) == digest
        assignments = [(['Cora', 'CiteSeer', 'Photo', 'Computers'], args.gpus[0]),
                       (['PubMed', 'CS', 'Physics'], args.gpus[1])]
        write(output / 'status.json', dict(status='running', pid=os.getpid(), started_utc=now(), expected=config['expected'], assignments=assignments))
        try:
            with ProcessPoolExecutor(max_workers=2, mp_context=mp.get_context('spawn')) as pool:
                futures = [pool.submit(worker, config, datasets, gpu) for datasets, gpu in assignments]
                for future in as_completed(futures): print(future.result(), flush=True)
            spec = importlib.util.spec_from_file_location('all7_report', HERE / 'analyze.py')
            report = importlib.util.module_from_spec(spec); spec.loader.exec_module(report)
            report.summarize(output)
            write(output / 'status.json', dict(status='complete', finished_utc=now(), completed=config['expected']))
        except Exception:
            write(output / 'status.json', dict(status='failed', failed_utc=now(), traceback=traceback.format_exc()))
            raise


if __name__ == '__main__':
    main()
