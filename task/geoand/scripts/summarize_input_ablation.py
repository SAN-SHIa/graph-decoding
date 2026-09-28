"""Summarize comparable input-ablation runs without mixing datasets or seeds."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd


GROUP_COLUMNS = ['dataset', 'n', 'graph', 'input_features', 'num_layers', 'epochs', 'lr', 'train_nodes', 'test_nodes', 'scale_extra_layers', 'dropout_p', 'dropout_extra_layers', 'architecture']
METRICS = ['dG_all', 'dG_train', 'dG_test']


def summarize(experiment_dir, expected_runs=None):
    experiment_dir = Path(experiment_dir)
    paths = sorted(experiment_dir.glob('main-*/metrics.csv'))
    if not paths:
        raise ValueError(f'No metrics.csv files found in {experiment_dir}')
    frames = []
    for path in paths:
        frame = pd.read_csv(path)
        for column, default in [('scale_extra_layers', False), ('dropout_p', 0.3), ('dropout_extra_layers', False), ('architecture', 'legacy')]:
            if column not in frame:
                frame[column] = default
        if 'num_layers' not in frame.columns:
            frame['num_layers'] = 3
        frame['run_dir'] = path.parent.name
        frames.append(frame)
    results = pd.concat(frames, ignore_index=True)
    if results.empty or not np.isfinite(results[METRICS].to_numpy()).all():
        raise ValueError('Missing or non-finite reconstruction metrics')
    keys = ['dataset', 'seed', 'graph', 'input_features']
    if results.duplicated(keys).any():
        raise ValueError('Duplicate dataset/seed/graph/input-mode rows; use a fresh batch directory')
    # Each main invocation must contain all three modes for both graph types.
    expected_modes = {'global', 'local', 'global_local'}
    for run_dir, group in results.groupby('run_dir'):
        pairs = set(zip(group['graph'], group['input_features']))
        if pairs != {(graph, mode) for graph in ('EBALL', 'KNN') for mode in expected_modes}:
            raise ValueError(f'Incomplete comparison in {run_dir}')
        for column in ['dataset', 'seed', 'n', 'num_layers', 'epochs', 'lr', 'train_nodes', 'test_nodes', 'scale_extra_layers', 'dropout_p', 'dropout_extra_layers', 'architecture']:
            if group[column].nunique() != 1:
                raise ValueError(f'Inconsistent {column} across input modes in {run_dir}')
    if expected_runs is not None and len(results) != expected_runs:
        raise ValueError(f'Expected {expected_runs} training runs, found {len(results)}')

    aggregates = {'seed_count': ('seed', 'nunique')}
    for metric in METRICS:
        aggregates[f'{metric}_mean'] = (metric, 'mean')
        aggregates[f'{metric}_std'] = (metric, 'std')
    summary = results.groupby(GROUP_COLUMNS, as_index=False).agg(**aggregates)
    # Paired deltas compare each variant against its matching seed/graph baseline.
    pair_keys = [column for column in GROUP_COLUMNS if column != 'input_features'] + ['seed']
    baseline = results[results['input_features'] == 'global'][pair_keys + METRICS]
    paired = results[results['input_features'] != 'global'].merge(
        baseline, on=pair_keys, suffixes=('', '_global'), validate='many_to_one')
    if len(paired) != 2 * len(baseline):
        raise ValueError('Every non-baseline result must have a matching global baseline')
    delta_aggregates = {'seed_count': ('seed', 'nunique')}
    for metric in METRICS:
        delta = f'{metric}_delta'
        paired[delta] = paired[metric] - paired[f'{metric}_global']
        delta_aggregates[f'{delta}_mean'] = (delta, 'mean')
        delta_aggregates[f'{delta}_std'] = (delta, 'std')
    deltas = paired.groupby(GROUP_COLUMNS, as_index=False).agg(**delta_aggregates)

    results.to_csv(experiment_dir / 'all_metrics.csv', index=False)
    summary.to_csv(experiment_dir / 'summary.csv', index=False)
    deltas.to_csv(experiment_dir / 'paired_deltas.csv', index=False)
    print(f'Summarized {len(results)} training runs; {len(results) // 6} dataset/seed comparisons: {experiment_dir}')
    return results, summary, deltas


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('experiment_dir', type=Path)
    parser.add_argument('--expected-runs', type=int)
    args = parser.parse_args()
    summarize(args.experiment_dir, args.expected_runs)


if __name__ == '__main__':
    main()
