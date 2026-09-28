"""Snapshot and run the original 11 datasets x 5 seeds x 2 graphs x 5 methods."""
import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import subprocess
import sys
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from geoand.runtime.snapshot import snapshot

DATASETS = dict(moon=900, circles=900, spiral=950, swissroll2d=670, scurve2d=730,
                clusters=770, grid=1280, ring=730, line=1080, wave=650, adult=558)
PROTOCOL = 'structural5_lr002_v2'
METHODS = ['uniform', 'bc_skip', 'gat', 'proposed', 'gin']


def summarize(batch, expected=None):
    frames = [pd.read_csv(path) for path in sorted(batch.glob('runs/*/metrics.csv'))]
    if not frames:
        return
    data = pd.concat(frames, ignore_index=True)
    unsupported = [row for path in sorted(batch.glob('runs/*/unsupported.json')) for row in json.loads(path.read_text())]
    pd.DataFrame(unsupported, columns=['dataset', 'seed', 'graph', 'architecture', 'reason']).to_csv(batch/'unsupported.csv', index=False)
    keys = ['dataset', 'seed', 'graph']
    if data.duplicated(keys+['architecture']).any():
        raise ValueError('Duplicate results')
    for field in ['targets_sha256', 'split_sha256', 'graph_sha256']:
        if (data.groupby(keys)[field].nunique() != 1).any():
            raise ValueError(f'Unpaired data: {field}')
    if 'protocol_version' in data and data.protocol_version.nunique() != 1:
        raise ValueError('Mixed experiment protocols')
    if 'structural_fields_sha256' in data and (data.groupby(keys).structural_fields_sha256.nunique() != 1).any():
        raise ValueError('Unpaired structural fields')
    data.to_csv(batch/'all_metrics.csv', index=False)
    summary = data.groupby(['dataset', 'graph', 'architecture'])[['dG_all', 'dG_train', 'dG_test', 'train_seconds']].agg(['mean', 'std', 'count'])
    summary.columns = ['_'.join(col) for col in summary.columns]
    summary.to_csv(batch/'summary.csv')
    paired = []
    for baseline in ('uniform', 'bc_skip'):
        reference = data[data.architecture == baseline][keys+['dG_all', 'dG_test']]
        joined = data.merge(reference, on=keys, suffixes=('', '_reference'), validate='many_to_one')
        joined = joined[joined.architecture != baseline].copy()
        joined['baseline'] = baseline
        joined['delta_dG_all'] = joined.dG_all - joined.dG_all_reference
        joined['delta_dG_test'] = joined.dG_test - joined.dG_test_reference
        paired.append(joined[keys+['architecture', 'baseline', 'delta_dG_all', 'delta_dG_test']])
    pd.concat(paired, ignore_index=True).to_csv(batch/'paired_deltas.csv', index=False)
    table = data.pivot_table(index=['dataset', 'graph'], columns='architecture', values='dG_test', aggfunc='mean').reindex(columns=METHODS)
    lines = ['# Recovery comparison', '', f'Completed fits: {len(data)}'+(f' / {expected}' if expected else ''),
             '', f'Unsupported fits: {len(unsupported)} (see unsupported.csv; graph connectivity is unchanged).', '', 'Mean held-out dG (lower is better). Partial cells may have different seed counts; see summary.csv.', '',
             '| Dataset | Graph | '+' | '.join(METHODS)+' |', '|---|---|'+ '|'.join(['---:']*len(METHODS))+'|']
    for (dataset, graph), row in table.iterrows():
        lines.append(f'| {dataset} | {graph} | '+' | '.join(f'{row[m]:.6g}' if pd.notna(row[m]) else ('unsupported' if any(r['dataset']==dataset and r['graph']==graph and r['architecture']==m for r in unsupported) else 'pending') for m in METHODS)+' |')
    settings = '; '.join(f'{method}: steps={sorted(group.epochs.unique().tolist())}, Adam lr={sorted(group.lr.unique().tolist())}' for method, group in data.groupby('architecture'))
    lines += ['', settings,
              'GAT/GIN inputs: fixed shared global+structural 5D fields.' if 'protocol_version' in data else 'Historical GAT/GIN inputs: resampled node identifiers.',
              'Graphs, node splits and targets are identical within each paired condition. Proposed uses CPU shortest paths and GPU reconstruction/training.',
              'Final updated weights are evaluated with dropout disabled. This is a comparison at fixed iteration budgets, not a learning-rate ablation.']
    (batch/'comparison.md').write_text('\n'.join(lines)+'\n')
    return len(data), len(unsupported)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpu', default='1')
    parser.add_argument('--seeds', nargs='+', type=int, default=list(range(5)))
    parser.add_argument('--datasets', nargs='+', choices=list(DATASETS), default=list(DATASETS))
    parser.add_argument('--output')
    parser.add_argument('--summarize-only', action='store_true')
    parser.add_argument('--resume', action='store_true', help='Keep complete cases and freeze a new source revision for remaining cases')
    args = parser.parse_args()
    project = Path(__file__).resolve().parents[1]
    batch = Path(args.output).resolve() if args.output else project/'outputs'/('recovery_comparison_'+datetime.now().strftime('%Y%m%d_%H%M%S'))
    if args.summarize_only:
        summarize(batch)
        return
    if args.resume:
        previous = json.loads((batch/'batch_protocol.json').read_text())
        if previous.get('protocol_version') != PROTOCOL or previous['seeds'] != args.seeds or previous['datasets'] != args.datasets:
            raise ValueError('Resume requires the same protocol, dataset list and seeds; use a new output directory')
    batch.mkdir(parents=True, exist_ok=args.resume)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=args.gpu, OMP_NUM_THREADS='4', OPENBLAS_NUM_THREADS='4', MKL_NUM_THREADS='4', PYTHONUNBUFFERED='1')
    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
    snapshot_root = batch
    if args.resume:
        snapshot_root = batch/'revisions'/datetime.now().strftime('%Y%m%d_%H%M%S')
        snapshot_root.mkdir(parents=True)
    source = snapshot(project, snapshot_root)
    expected = len(args.seeds)*len(args.datasets)*10
    (batch/'batch_protocol.json').write_text(json.dumps(dict(vars(args), protocol_version=PROTOCOL, expected_fits=expected, epochs=100, lr=.002, gat_gin_input="global_local_5D", n=5000, methods=METHODS), indent=2)+'\n')
    (batch/'batch_status.txt').write_text('running\n')
    print(f'OUTPUT={batch}', flush=True)
    try:
        for seed in args.seeds:
            for dataset in args.datasets:
                out = batch/'runs'/f'{dataset}-seed{seed}'
                if args.resume and (out/'status.txt').exists() and (out/'status.txt').read_text().strip() == 'complete':
                    print(f'Keeping completed {dataset} seed={seed}', flush=True)
                    continue
                if out.exists():
                    archive = batch/'incomplete_attempts'/datetime.now().strftime('%Y%m%d_%H%M%S')
                    archive.mkdir(parents=True, exist_ok=True)
                    out.rename(archive/out.name)
                out.mkdir(parents=True)
                command = [sys.executable, '-m', 'geoand.compare_recovery', '--dataset', dataset,
                           '--K', str(DATASETS[dataset]), '--seed', str(seed), '--output', str(out)]
                print(f'Starting {dataset} seed={seed}', flush=True)
                with (out/'console.log').open('w') as log:
                    frozen_env = dict(env, PYTHONPATH=str(source/'task') + ((':' + env['PYTHONPATH']) if env.get('PYTHONPATH') else ''))
                    result = subprocess.run(command, cwd=source/'task', env=frozen_env, stdout=log, stderr=subprocess.STDOUT)
                summarize(batch, expected)
                if result.returncode:
                    raise RuntimeError(f'{dataset} seed {seed} failed, exit {result.returncode}; see {out}/console.log')
        completed, unsupported = summarize(batch, expected)
        if completed + unsupported != expected:
            raise RuntimeError('Unexpected attempted fit count')
        status = 'complete' if not unsupported else f'complete_with_unsupported ({completed} completed, {unsupported} unsupported)'
        (batch/'batch_status.txt').write_text(status+'\n')
    except BaseException as error:
        (batch/'batch_status.txt').write_text(f'failed: {error}\n')
        raise


if __name__ == '__main__':
    main()
