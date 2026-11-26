"""Run and audit the all-descriptor experiment with frozen historical inputs."""
import argparse
import csv
from datetime import datetime, timezone
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback

import numpy as np
import torch
from threadpoolctl import threadpool_limits
from torch_geometric.data import Data

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
sys.path.insert(0, str(HERE))
from encoders import BCSkip, SkipLandmarkEncoder, Geometry13, Downstream13, shared_state

spec = importlib.util.spec_from_file_location('all13_reference', PROJECT / 'reproduction/anchor_high_budget_20261019/run.py')
reference = importlib.util.module_from_spec(spec)
spec.loader.exec_module(reference)
ROOT = PROJECT / 'task/geoand/outputs'
DEFAULT = ROOT / 'local_structure_all_20261109'
VARIANTS = ('EDC', 'EDC_zero13', 'ALL13')
CHANNELS = ('E', 'D', 'C', 'H', 'core', 'PR', 'BC64', 'CLOSE64', 'CI1', 'CI2', 'ST', 'TRI', 'CR')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    path = Path(path)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


def array_hash(*values):
    digest = hashlib.sha256()
    for value in values:
        value = np.ascontiguousarray(value)
        digest.update(str((value.shape, value.dtype.str)).encode())
        digest.update(value.tobytes())
    return digest.hexdigest()


def state_hash(state):
    h = hashlib.sha256()
    for key, value in sorted(state.items()):
        a = value.detach().cpu().contiguous().numpy()
        h.update(key.encode()); h.update(str((a.shape, a.dtype.str)).encode()); h.update(a.tobytes())
    return h.hexdigest()


def now():
    return datetime.now(timezone.utc).isoformat()


def cases(seeds):
    # Round-robin across tasks gives early verification of every condition.
    return [(task, dataset, seed, graph) for seed in seeds for task, dataset, graph in (
        ('geometry', 'moon', 'EBALL'), ('geometry', 'moon', 'KNN'),
        ('geometry', 'swissroll2d', 'EBALL'), ('geometry', 'swissroll2d', 'KNN'),
        ('downstream', 'Cora', 'native'), ('downstream', 'PubMed', 'native'))]


def source_files():
    paths = set(HERE.glob('*.py')) | {HERE / 'PLAN.md', Path(reference.__file__), Path(reference.rules.__file__)}
    for task in ('geometry', 'downstream'):
        paths.update(reference.load_study(task).source_files())
    return sorted(paths)


def read_features(task, dataset, seed, tag):
    records, arrays, provenance = [], [], {}
    for round_number in (1, 2):
        root = ROOT / f'local_structure_round{round_number}_20261020'
        assert json.loads((root / 'qa.json').read_text())['passed']
        folder = root / task / dataset / f'seed{seed}' / tag
        meta = json.loads((folder / 'input.json').read_text())
        path = folder / 'shared_features.npz'
        assert sha(path) == meta['shared_features_sha256']
        assert json.loads((folder / 'group_audit.json').read_text())['passed']
        with np.load(path) as data:
            saved = {key: data[key].copy() for key in data.files}
        assert array_hash(saved['positions']) == meta['positions_sha256']
        for key in ('input.json', 'shared_features.npz', 'split.npz', 'group_audit.json'):
            provenance[str(folder / key)] = sha(folder / key)
        provenance[str(root / 'qa.json')] = sha(root / 'qa.json')
        records.append(meta); arrays.append(saved)
    first, second = arrays
    for key in ('graph_sha256', 'split_sha256', 'positions_sha256', 'input_sha256'):
        assert records[0][key] == records[1][key], key
    for key in ('original', 'positions', 'anchor_nodes'):
        np.testing.assert_array_equal(first[key], second[key])
    n = len(first['original'])
    np.testing.assert_array_equal(first['anchor_nodes'], np.random.RandomState(seed).choice(n, 500, replace=False))
    # Recheck raw-to-standardized definitions independently of cache hashes.
    for values, mapping in ((first, {'H': 'h', 'core': 'core'}),
                            (second, {key: key for key in CHANNELS[5:]})):
        for key, raw_key in mapping.items():
            raw = values[raw_key + '_raw'].astype(np.float64)
            expected = ((raw - raw.mean()) / (raw.std() + 1e-9)).astype(np.float32)
            np.testing.assert_array_equal(values[key], expected)
    matrix = np.column_stack([first['original'], first['H'], first['core'],
                              *[second[key] for key in CHANNELS[5:]]]).astype(np.float32)
    assert matrix.shape == (n, 13) and np.isfinite(matrix).all()
    assert first['positions'].shape == (n, 500) and np.isfinite(first['positions']).all()
    return matrix, first['positions'], first['anchor_nodes'], records[0], provenance


def select(matrix, variant):
    if variant == 'EDC':
        return matrix[:, :3].copy()
    selected = matrix.copy()
    if variant == 'EDC_zero13':
        selected[:, 3:] = 0
    elif variant != 'ALL13':
        raise ValueError(variant)
    return selected


def numpy_dg(truth, prediction):
    a, b = np.asarray(truth, dtype=np.float64), np.asarray(prediction, dtype=np.float64)
    u, _, vh = np.linalg.svd(a.T @ b)
    return float(np.square(a @ (u @ vh) - b).sum(1).mean())


def construct(task, variant, landmarks=500, output_dim=None):
    if task == 'geometry':
        return (BCSkip if variant == 'EDC' else Geometry13)(landmarks, output_dim=output_dim or 2)
    return (SkipLandmarkEncoder if variant == 'EDC' else Downstream13)(landmarks, dim=output_dim or 8)


def load_case(study, task, dataset, seed, tag, matrix, metadata):
    if task == 'geometry':
        prepared, source = reference.prepared_geometry(study, dataset, seed)
        graph = prepared['graphs'][tag]
        fields = graph['fields']
        assert graph['graph_sha256'] == metadata['graph_sha256']
        assert prepared['split_sha256'] == metadata['split_sha256']
        other = dict(prepared=prepared, edges=graph['edge_index'], fields=fields, source=source)
    else:
        graph, labels, masks, meta = study.load_graph(dataset, 0)
        assert meta['graph_sha256'] == metadata['graph_sha256']
        assert array_hash(*(masks[k].numpy() for k in ('train', 'val', 'test'))) == metadata['split_sha256']
        fields = torch.cat((graph.base, graph.structural), 1)
        other = dict(graph=graph, labels=labels, masks=masks, fields=fields, edges=graph.edge_index)
    np.testing.assert_array_equal(fields[:, 2:].numpy(), matrix[:, :3])
    assert array_hash(other['edges'].numpy(), fields.numpy()) == metadata['input_sha256']
    return other


def audit(dest, result, task, study, other, structural, positions, device):
    assert sha(dest / 'model.pt') == result['checkpoint_sha256']
    state = torch.load(dest / 'model.pt', map_location='cpu', weights_only=True)
    assert all(torch.isfinite(v).all() for v in state.values())
    assert array_hash(structural) == result['structural_sha256']
    model = construct(task, result['variant']).to(device)
    model.load_state_dict(state if task == 'geometry' else {k.removeprefix('encoder.'): v for k, v in state.items()})
    model.eval()
    if task == 'geometry':
        payload = dest / 'predictions.npz'
        with np.load(payload) as data:
            saved = data['reconstruction'].copy()
        fields = torch.cat((other['fields'][:, :2], torch.from_numpy(structural)), 1)
        with torch.no_grad():
            replay = model(Data(x=fields.to(device), edge_index=other['edges'].to(device),
                                positions=positions.to(device))).cpu().numpy()
        np.testing.assert_allclose(replay, saved, rtol=1e-5, atol=1e-6)
        for part in ('train', 'val'):
            idx = other['prepared']['indices'][part].numpy()
            measured = numpy_dg(other['prepared']['x'][idx], saved[idx])
            np.testing.assert_allclose(measured, result[part + '_dG'], rtol=1e-4, atol=1e-7)
    else:
        payload = dest / 'embeddings.npz'
        with np.load(payload) as data:
            saved = data['embedding'].copy()
            probes, predictions = study.linear_probes(saved, other['labels'], other['masks'])
            assert probes == result['probes']
            for key, value in predictions.items():
                np.testing.assert_array_equal(value, data[key])
        graph = other['graph']; graph.structural = torch.from_numpy(structural.copy())
        with torch.no_grad():
            replay = model(graph.to(device), positions.to(device)).cpu().numpy()
        np.testing.assert_allclose(replay, saved, rtol=1e-5, atol=1e-6)
    assert np.isfinite(saved).all()
    assert sha(payload) == result['payload_sha256']
    with (dest / 'history.csv').open() as handle:
        assert len(list(csv.DictReader(handle))) == result['epochs']
    return dict(passed=True, checkpoint_forward_replayed=True, metrics_recomputed=True,
                full_probe_replay=task == 'downstream', checkpoint_sha256=sha(dest / 'model.pt'),
                payload_sha256=sha(payload))


def run_group(config, case):
    task, dataset, seed, tag = case
    for path, digest in config['source_hashes'].items():
        assert sha(PROJECT / path) == digest, path
    torch.use_deterministic_algorithms(task == 'downstream')
    study = reference.load_study(task)
    matrix, position_array, anchors, meta, provenance = read_features(*case)
    other = load_case(study, *case, matrix, meta)
    positions = torch.from_numpy(position_array)
    folder = Path(config['output']) / task / dataset / f'seed{seed}' / tag
    folder.mkdir(parents=True, exist_ok=True)
    input_record = dict(channels=CHANNELS, source_hashes=provenance, graph_sha256=meta['graph_sha256'],
                        split_sha256=meta['split_sha256'], positions_sha256=meta['positions_sha256'],
                        structural13_sha256=array_hash(matrix), anchor_nodes=anchors.tolist())
    if (folder / 'input.json').exists():
        previous = json.loads((folder / 'input.json').read_text())
        assert previous == json.loads(json.dumps(input_record))
    write(folder / 'input.json', input_record)
    np.savez_compressed(folder / 'structural13.npz', features=matrix, channels=CHANNELS)
    seen, completed = {}, []
    for variant in VARIANTS:
        structural = select(matrix, variant)
        dest = folder / variant; dest.mkdir(exist_ok=True)
        result_path = dest / 'result.json'
        if result_path.exists():
            result = json.loads(result_path.read_text())
            assert result['experiment_id'] == config['experiment_id']
            write(dest / 'audit.json', audit(dest, result, task, study, other, structural, positions, config['device']))
            completed.append(result)
            continue
        assert shutil.disk_usage(PROJECT).free > 5 * 1024**3, 'Less than 5GiB disk reserve'
        def factory(*args, **kwargs):
            model = construct(task, variant)
            seen.update(initial_state_sha256=state_hash(model.state_dict()),
                        shared_initial_sha256=state_hash(shared_state(model.state_dict())))
            return model
        print(f'START {task} {dataset} seed{seed} {tag} {variant}', flush=True)
        started = time.perf_counter()
        if task == 'geometry':
            study.BCSkip = factory
            fields = torch.cat((other['fields'][:, :2], torch.from_numpy(structural)), 1)
            rec, state, history, stats = study.fit_geometry(other['prepared']['x'], fields, other['edges'],
                positions, other['prepared']['indices'], seed, config['geometry_epochs'], config['device'])
            torch.save(state, dest / 'model.pt')
            np.savez_compressed(dest / 'predictions.npz', reconstruction=rec)
            with (dest / 'history.csv').open('w', newline='') as handle:
                writer = csv.writer(handle); writer.writerow(['epoch', 'train_dG']); writer.writerows(history)
            result = dict(epochs=config['geometry_epochs'], **stats)
            payload = dest / 'predictions.npz'
        else:
            graph = other['graph']; graph.structural = torch.from_numpy(structural.copy())
            captured = {}
            def emit(epoch, embedding, details, state):
                probes, predictions = study.linear_probes(embedding, other['labels'], other['masks'])
                torch.save(state, dest / 'model.pt')
                np.savez_compressed(dest / 'embeddings.npz', embedding=embedding, **predictions)
                with (dest / 'history.csv').open('w', newline='') as handle:
                    writer = csv.DictWriter(handle, fieldnames=list(details['history'][0]))
                    writer.writeheader(); writer.writerows(details['history'])
                captured.update(epochs=epoch, training_seconds=details['training_seconds'],
                    parameters=details['trainable_parameters'], peak_cuda_allocated_bytes=details['peak_cuda_allocated_bytes'],
                    probes=probes)
            original = study.fit.__globals__['make_encoder']
            study.fit.__globals__['make_encoder'] = factory
            try:
                study.fit('edge_lr004', graph, positions, seed, [config['downstream_epochs']], config['device'], emit, 400)
            finally:
                study.fit.__globals__['make_encoder'] = original
            result = captured
            payload = dest / 'embeddings.npz'
        result.update(experiment_id=config['experiment_id'], task=task, dataset=dataset, seed=seed, graph=tag,
            variant=variant, channels=3 if variant == 'EDC' else 13, anchors=500, **seen,
            graph_sha256=meta['graph_sha256'], split_sha256=meta['split_sha256'],
            positions_sha256=meta['positions_sha256'], structural_sha256=array_hash(structural),
            checkpoint_sha256=sha(dest / 'model.pt'), payload_sha256=sha(payload), selection_uses_test=False)
        write(dest / 'audit.json', audit(dest, result, task, study, other, structural, positions, config['device']))
        result['fit_evaluate_audit_seconds'] = time.perf_counter() - started
        write(result_path, result)
        completed.append(result)
        value = result['val_dG'] if task == 'geometry' else result['probes']['tuned']['val']['accuracy']
        print(f'DONE {task} {dataset} seed{seed} {tag} {variant} validation={value:.8g}', flush=True)
        torch.cuda.empty_cache()
        results = list(Path(config['output']).glob('*/*/seed*/*/*/result.json'))
        write(Path(config['output']) / 'progress.json', dict(completed=len(results), expected=config['expected'],
              updated_utc=now(), latest=dict(task=task, dataset=dataset, seed=seed, graph=tag, variant=variant)))
    assert len({r['shared_initial_sha256'] for r in completed}) == 1
    assert completed[1]['initial_state_sha256'] == completed[2]['initial_state_sha256']
    assert completed[1]['parameters'] == completed[2]['parameters'] == completed[0]['parameters'] + 5120
    write(folder / 'group_audit.json', dict(passed=True, shared_initialization=True,
        identical_expanded_initialization=True, identical_graph_split_positions=True,
        parameter_counts={r['variant']: r['parameters'] for r in completed}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=DEFAULT)
    parser.add_argument('--device', default='cuda:2')
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--detach', action='store_true')
    args = parser.parse_args()
    output = args.output.resolve(); output.mkdir(parents=True, exist_ok=True)
    if args.detach:
        env = dict(os.environ, CUBLAS_WORKSPACE_CONFIG=':4096:8', OMP_NUM_THREADS='1',
                   OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1', PYTHONDONTWRITEBYTECODE='1')
        with (output / 'run.log').open('a') as log:
            child = subprocess.Popen([sys.executable, '-B', '-u', str(HERE / 'run.py'),
                *[arg for arg in sys.argv[1:] if arg != '--detach']], cwd=PROJECT,
                stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, env=env, start_new_session=True)
        write(output / 'launch.json', dict(pid=child.pid, started_utc=now(), log=str(output / 'run.log')))
        print(json.dumps(dict(pid=child.pid, output=str(output))))
        return
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    torch.set_num_threads(1); torch.set_num_interop_threads(1)
    torch.cuda.set_device(args.device)
    jobs = cases([0] if args.smoke else list(range(5)))
    hashes = {str(p.relative_to(PROJECT)): sha(p) for p in source_files()}
    config = dict(variants=VARIANTS, channels=CHANNELS, seeds=[0] if args.smoke else list(range(5)),
        anchors=500, geometry_epochs=2 if args.smoke else 100, downstream_epochs=2 if args.smoke else 400,
        smoke=args.smoke, expected=len(jobs)*len(VARIANTS), source_hashes=hashes,
        feature_reference_rounds=['local_structure_round1_20261020', 'local_structure_round2_20261020'])
    config['experiment_id'] = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    config.update(output=str(output), device=args.device)
    with (output / '.run.lock').open('a') as lock, threadpool_limits(limits=1):
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (output / 'config.json').exists():
            assert args.resume, 'Existing experiment requires --resume'
            assert json.loads((output / 'config.json').read_text())['experiment_id'] == config['experiment_id']
        write(output / 'config.json', config)
        for path, digest in hashes.items():
            target = output / 'source' / path; target.parent.mkdir(parents=True, exist_ok=True)
            if not target.exists():
                shutil.copy2(PROJECT / path, target)
            assert sha(target) == digest
        write(output / 'status.json', dict(status='running', pid=os.getpid(), started_utc=now(), expected=config['expected']))
        try:
            for case in jobs:
                run_group(config, case)
            from analyze import summarize
            summarize(output)
            write(output / 'status.json', dict(status='complete', finished_utc=now(), completed=config['expected']))
        except Exception:
            failure = dict(status='failed', failed_utc=now(), traceback=traceback.format_exc())
            write(output / 'failure.json', failure); write(output / 'status.json', failure)
            raise


if __name__ == '__main__':
    main()
