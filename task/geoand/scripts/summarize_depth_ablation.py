"""Summarize seed-paired GraphSAGE depth comparisons against depth 3."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import yaml


METRICS = ['dG_all', 'dG_train', 'dG_test']
FIXED = ['dataset', 'n', 'graph', 'input_features', 'epochs', 'lr', 'train_nodes', 'test_nodes', 'scale_extra_layers', 'dropout_p', 'dropout_extra_layers', 'architecture']
GROUPS = FIXED + ['num_layers', 'num_parameters']


def with_dropout_defaults(frame):
    """Historical batches used p=.3 at the first two blocks only."""
    frame = frame.copy()
    for column, default in [('dropout_p', 0.3), ('dropout_extra_layers', False), ('architecture', 'legacy')]:
        if column not in frame:
            frame[column] = default
    return frame


def summarize(experiment_dir, depths=(1, 2, 3, 4, 5), expected_runs=None, reference_dir=None):
    root = Path(experiment_dir)
    depths = tuple(depths)
    if len(set(depths)) != len(depths) or 3 not in depths or any(depth < 1 for depth in depths):
        raise ValueError('Depths must be distinct positive integers including baseline 3')
    frames = []
    for path in sorted(root.glob('main-*/metrics.csv')):
        frame = with_dropout_defaults(pd.read_csv(path))
        frame['run_dir'] = path.parent.name
        frames.append(frame)
    if not frames:
        raise ValueError(f'No metrics files in {root}')
    results = pd.concat(frames, ignore_index=True)
    if 'scale_extra_layers' not in results:
        results['scale_extra_layers'] = False  # Historical batches predate extra gates.
    if results.scale_extra_layers.isna().any() or results.scale_extra_layers.nunique() != 1:
        raise ValueError('A depth batch must use one consistent extra-layer scaling setting')
    for column in ('dropout_p', 'dropout_extra_layers', 'architecture'):
        if results[column].isna().any() or results[column].nunique() != 1:
            raise ValueError(f'A depth batch must use one consistent {column} setting')
    if not results.architecture.isin(['legacy', 'uniform']).all():
        raise ValueError('Unknown architecture')
    if results.architecture.eq('uniform').all():
        if not results.scale_extra_layers.eq(True).all() or not results.dropout_extra_layers.eq(True).all():
            raise ValueError('Uniform architecture must enable scaling and dropout in every block')
        expected_dropout = results.num_layers * results.dropout_p.gt(0)
        if not results.num_scale_branches.eq(results.num_layers).all() or not results.num_dropout_sites.eq(expected_dropout).all():
            raise ValueError('Uniform architecture requires L gates and L dropout sites (or zero sites when p=0)')
    if not results.dropout_p.ge(0).all() or not results.dropout_p.lt(1).all():
        raise ValueError('dropout_p must be in [0,1)')
    if not results.dropout_extra_layers.isin([True, False]).all():
        raise ValueError('dropout_extra_layers must be boolean')
    if results.empty or not np.isfinite(results[METRICS + ['train_seconds']].to_numpy()).all():
        raise ValueError('Missing or non-finite results')
    if results.duplicated(['dataset', 'seed', 'graph', 'input_features', 'num_layers']).any():
        raise ValueError('Duplicate dataset/seed/graph/input/depth results')
    for run_dir, group in results.groupby('run_dir'):
        pairs = set(zip(group.graph, group.num_layers))
        if pairs != {(graph, depth) for graph in ('EBALL', 'KNN') for depth in depths}:
            raise ValueError(f'Incomplete depth comparison: {run_dir}')
        for column in [column for column in FIXED if column != 'graph'] + ['seed']:
            if group[column].nunique() != 1:
                raise ValueError(f'Inconsistent {column} across depths: {run_dir}')
    if expected_runs is not None and len(results) != expected_runs:
        raise ValueError(f'Expected {expected_runs} fits; found {len(results)}')

    aggregates = {'seed_count': ('seed', 'nunique')}
    for metric in METRICS + ['train_seconds']:
        aggregates[f'{metric}_mean'] = (metric, 'mean')
        aggregates[f'{metric}_std'] = (metric, 'std')
    summary = results.groupby(GROUPS, as_index=False).agg(**aggregates)
    pair_keys = FIXED + ['seed']
    baseline = results[results.num_layers == 3][pair_keys + METRICS]
    paired = results[results.num_layers != 3].merge(
        baseline, on=pair_keys, suffixes=('', '_depth3'), validate='many_to_one')
    if len(paired) != (len(depths) - 1) * len(baseline):
        raise ValueError('Missing matching depth-3 baseline')
    aggregates = {'seed_count': ('seed', 'nunique')}
    for metric in METRICS:
        delta = f'{metric}_delta'
        paired[delta] = paired[metric] - paired[f'{metric}_depth3']
        aggregates[f'{delta}_mean'] = (delta, 'mean')
        aggregates[f'{delta}_std'] = (delta, 'std')
    deltas = paired.groupby(GROUPS, as_index=False).agg(**aggregates)
    results.to_csv(root / 'all_metrics.csv', index=False)
    summary.to_csv(root / 'depth_summary.csv', index=False)
    deltas.to_csv(root / 'paired_depth_deltas.csv', index=False)
    if reference_dir is not None:
        compare_scaling_reference(root, results, reference_dir)
    if expected_runs is not None:
        write_report(root, summary, len(results), depths)
    print(f'Summarized {len(results)} fits; {len(results) // (2 * len(depths))} dataset/seed depth comparisons: {root}')
    return results, summary, deltas


# Semantic colors from /home/lirq/yanglei/visualize-skill.md.
COLORS = {
    "navy": "#011E60", "blue": "#0167F0", "teal_dark": "#008A94",
    "blue_fill": "#C4DBFF", "mint_fill": "#C4F6EF", "panel": "#F0F6FF",
    "text": "#2B2B2B", "muted": "#6B6B6B", "grid": "#D9DDE2", "canvas": "#FFFFFF",
}
# ByteDance brand colors from https://www.brandcolorcode.com/bytedance.
BYTEDANCE = {"blue": "#115FB3", "turquoise": "#00CBD4"}
GRAPH_STYLES = {
    "EBALL": {"label": "E-ball", "color": BYTEDANCE["blue"], "marker": "o", "linestyle": "-"},
    "KNN": {"label": "KNN", "color": BYTEDANCE["turquoise"], "marker": "s", "linestyle": "--"},
}
DATASET_ORDER = ["moon", "circles", "spiral", "swissroll2d", "scurve2d", "clusters",
                 "grid", "ring", "line", "wave", "adult"]
DATASET_LABELS = {"moon": "Moon", "circles": "Circles", "spiral": "Spiral",
                  "swissroll2d": "Swiss roll 2D", "scurve2d": "S-curve 2D",
                  "clusters": "Clusters", "grid": "Grid", "ring": "Ring",
                  "line": "Line", "wave": "Wave", "adult": "Adult"}


def plot_depth_comparison(root, summary, depths, metric, label):
    """Plot a compact publication-style depth comparison.

    Mean curves are drawn over individual seed results. Each dataset uses an
    independent logarithmic y axis because errors span several orders of
    magnitude; both graph constructions retain the same scale within a panel.
    """
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FuncFormatter, LogLocator, MaxNLocator

    helvetica_path = (Path(__file__).resolve().parents[2] /
                      '.local/share/fonts/HelveticaNeue/HelveticaNeue-Regular.otf')
    if not helvetica_path.is_file():
        raise FileNotFoundError(f'Missing required plot font: {helvetica_path}')
    font_manager.fontManager.addfont(str(helvetica_path))
    plot_font = font_manager.FontProperties(fname=str(helvetica_path)).get_name()

    root = Path(root)
    depths = sorted(depths)
    panels = list(summary.groupby(['dataset', 'input_features'], sort=False))
    order = {name: index for index, name in enumerate(DATASET_ORDER)}
    panels.sort(key=lambda item: (order.get(item[0][0], len(order)), item[0]))
    if not panels:
        raise ValueError('Cannot plot an empty depth summary')

    raw_path = root / 'all_metrics.csv'
    raw = with_dropout_defaults(pd.read_csv(raw_path)) if raw_path.is_file() else None
    if raw is not None and metric not in raw:
        raw = None

    def log_tick(value, _position):
        if value <= 0:
            return ''
        if value >= 1000 or value < 0.001:
            exponent = int(np.floor(np.log10(value) + 1e-10))
            mantissa = value / 10 ** exponent
            if np.isclose(mantissa, 1):
                return rf'$10^{{{exponent}}}$'
        return f'{value:g}'

    nrows = (len(panels) + 3) // 3  # One extra panel summarizes best-depth counts.
    styles = {
        'font.family': plot_font, 'font.weight': 'regular',
        'font.size': 7.5, 'axes.labelsize': 8, 'axes.titlesize': 8.5,
        'axes.titleweight': 'regular', 'legend.fontsize': 7.5,
        'text.color': COLORS['text'],
        'axes.labelcolor': COLORS['text'], 'xtick.color': COLORS['text'],
        'ytick.color': COLORS['text'], 'axes.edgecolor': '#C8CDD3',
        'axes.linewidth': 0.45, 'axes.spines.top': False,
        'axes.spines.right': False, 'figure.facecolor': COLORS['canvas'],
        'axes.facecolor': COLORS['canvas'], 'savefig.facecolor': COLORS['canvas'],
        'pdf.fonttype': 42, 'ps.fonttype': 42, 'svg.fonttype': 'none',
        'axes.unicode_minus': False, 'mathtext.fontset': 'cm',
        'lines.linewidth': 1.45, 'lines.markersize': 3.6,
    }
    best_rows = []
    with plt.rc_context(styles):
        height = 2.0 * nrows + 0.75
        fig, axes = plt.subplots(nrows, 3, figsize=(7.25, height), squeeze=False)
        fig.subplots_adjust(left=0.085, right=0.985, top=0.895, bottom=0.055,
                            wspace=0.32, hspace=0.46)
        uniform = 'architecture' in summary and summary.architecture.eq('uniform').all()
        model_label = 'Uniform GraphSAGE' if uniform else 'GraphSAGE'
        fig.suptitle(f'{model_label} depth ablation — {label.lower()}', x=0.085,
                     y=0.976, ha='left', fontsize=10.5, fontweight='regular',
                     color='#000000')
        handles = [Line2D([], [], linewidth=1.55, markersize=4.0, **style)
                   for style in GRAPH_STYLES.values()]
        handles.append(Line2D([], [], color='#333333', marker='o',
                              markerfacecolor='none', markeredgewidth=0.9,
                              linestyle='none', markersize=6, label='Lowest mean'))
        fig.legend(handles=handles, loc='upper left', bbox_to_anchor=(0.083, 0.946),
                   ncol=3, frameon=False, handlelength=2.3, columnspacing=1.8,
                   borderaxespad=0)

        for ax, ((dataset, mode), group) in zip(axes.flat, panels):
            dataset_label = DATASET_LABELS.get(dataset, dataset)
            ax.set_title(dataset_label, loc='left', pad=5,
                         fontweight='regular', color='#000000')
            panel_values = []
            for graph_index, (graph, style) in enumerate(GRAPH_STYLES.items()):
                subset = group[group.graph == graph]
                if subset.empty:
                    continue
                if subset.num_layers.duplicated().any():
                    raise ValueError(f'Duplicate plotted depths: {dataset}/{graph}/{mode}')
                indexed = subset.set_index('num_layers').loc[depths]
                mean = indexed[f'{metric}_mean'].to_numpy(dtype=float)
                panel_values.extend(mean)

                if raw is not None:
                    raw_subset = raw[(raw.dataset == dataset) & (raw.graph == graph) &
                                     (raw.input_features == mode) & raw.num_layers.isin(depths)]
                    if not raw_subset.empty:
                        seed_order = {seed: index for index, seed in
                                      enumerate(sorted(raw_subset.seed.unique()))}
                        offsets = np.linspace(-0.035, 0.035, max(1, len(seed_order)))
                        method_offset = -0.075 if graph_index == 0 else 0.075
                        xs = [float(row.num_layers) + method_offset + offsets[seed_order[row.seed]]
                              for row in raw_subset.itertuples(index=False)]
                        ys = raw_subset[metric].to_numpy(dtype=float)
                        panel_values.extend(ys)
                        ax.scatter(xs, ys, s=8, marker=style['marker'],
                                   color=style['color'], alpha=0.18,
                                   linewidths=0, zorder=1)

                line_style = dict(style)
                line_style.pop('label', None)
                ax.plot(depths, mean, markeredgecolor=COLORS['canvas'],
                        markeredgewidth=0.45, zorder=3, **line_style)
                minimum = float(np.min(mean))
                mask = mean == minimum  # Preserve exact ties.
                best_depths = np.asarray(depths)[mask]
                ax.scatter(best_depths, mean[mask], marker=style['marker'], s=42,
                           facecolors='none', edgecolors='#333333',
                           linewidths=0.9, zorder=5)
                best_rows.append({'dataset': dataset, 'graph': graph,
                                  'input_features': mode,
                                  'best_depths': best_depths.tolist(),
                                  'minimum_mean': minimum})

            positive = np.asarray(panel_values)
            positive = positive[np.isfinite(positive) & (positive > 0)]
            if not len(positive):
                raise ValueError(f'No positive finite values for {dataset}/{mode}')
            log_min, log_max = np.log10(positive.min()), np.log10(positive.max())
            span = max(log_max - log_min, 0.35)
            ax.set_yscale('log')
            ax.set_ylim(10 ** (log_min - 0.10 * span), 10 ** (log_max + 0.13 * span))
            ax.set_xlim(min(depths) - 0.38, max(depths) + 0.38)
            ax.set_xticks(depths)
            ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1, 2, 5), numticks=7))
            ax.yaxis.set_major_formatter(FuncFormatter(log_tick))
            ax.yaxis.set_minor_formatter(FuncFormatter(lambda *_: ''))
            ax.tick_params(axis='both', which='both', length=0)
            ax.tick_params(axis='x', pad=2.5, labelsize=6.8)
            ax.tick_params(axis='y', pad=2.5, labelsize=6.5)
            ax.grid(axis='y', which='major', color=COLORS['grid'], linewidth=0.45,
                    linestyle=(0, (1.5, 2.2)))
            ax.set_axisbelow(True)

        summary_ax = list(axes.flat)[len(panels)]
        summary_ax.set_title('Best-depth frequency', loc='left', pad=5,
                             fontweight='regular', color='#000000')
        for graph, style in GRAPH_STYLES.items():
            counts = []
            for depth_index, depth in enumerate(depths):
                count = 0
                for (_dataset, _mode), panel_group in panels:
                    subset = panel_group[panel_group.graph == graph]
                    values = (subset.set_index('num_layers').loc[depths]
                              [f'{metric}_mean'].to_numpy(dtype=float))
                    count += int(values[depth_index] == values.min())
                counts.append(count)
            line_style = dict(style)
            line_style.pop('label', None)
            summary_ax.plot(depths, counts, markeredgecolor=COLORS['canvas'],
                            markeredgewidth=0.45, **line_style)
        summary_ax.set_xlim(min(depths) - 0.38, max(depths) + 0.38)
        summary_ax.set_xticks(depths)
        summary_ax.set_ylim(-0.2, max(6, summary_ax.get_ylim()[1] + 0.5))
        summary_ax.yaxis.set_major_locator(MaxNLocator(integer=True, nbins=4))
        summary_ax.tick_params(axis='both', which='both', length=0)
        summary_ax.tick_params(axis='x', pad=2.5, labelsize=6.8)
        summary_ax.tick_params(axis='y', pad=2.5, labelsize=6.5)
        summary_ax.grid(axis='y', color=COLORS['grid'], linewidth=0.45,
                        linestyle=(0, (1.5, 2.2)))
        summary_ax.set_axisbelow(True)
        for ax in list(axes.flat)[len(panels) + 1:]:
            ax.set_visible(False)
        fig.text(0.018, 0.49, r'Reconstruction error $d_G$ (log scale)', rotation=90,
                 va='center', fontsize=8, color=COLORS['text'])
        fig.text(0.535, 0.018, 'Number of GraphSAGE layers', ha='center', fontsize=8)
        for extension in ('png', 'pdf', 'svg'):
            fig.savefig(root / f'depth_{metric}.{extension}', dpi=300,
                        bbox_inches='tight', pad_inches=0.035)
        plt.close(fig)
    return best_rows

def write_report(root, summary, num_fits, depths):
    depths = sorted(depths)
    groups = list(summary.groupby(['dataset', 'graph', 'input_features'], sort=True))
    summary = with_dropout_defaults(summary)
    scaled = bool(summary.scale_extra_layers.iloc[0])
    probability = float(summary.dropout_p.iloc[0])
    extra_dropout = bool(summary.dropout_extra_layers.iloc[0])
    dropout_description = (f'Dropout(p={probability:g}) follows LeakyReLU in every 128-channel block.' if extra_dropout
                           else f'Dropout(p={probability:g}) follows LeakyReLU in the first two blocks only.')
    uniform = summary.architecture.eq('uniform').all()
    if uniform:
        architecture_description = 'Depth L means exactly L complete 128-channel GraphSAGE blocks. Each block has one independent Linear(3,128) structural gate and dropout after LeakyReLU. Every depth, including 1 and 2, uses the same pointwise 128-to-64-to-32-to-2 MLP head with no graph aggregation, scaling or dropout in the head.'
        extra_description = dropout_description
        initialization_description = 'Common block prefixes (convolutions and gates) and the complete output head have identical initial parameters across depths for a fixed seed. Initial training RNG state is identical; more dropout sites consume additional random draws during training.'
    else:
        architecture_description = 'The number of SAGEConv neighbor-aggregation operations changes. The first two gates and processing blocks are retained. At depths 1/2, removed convolutions become pointwise Linear layers. Above depth 3, extra 128-to-128 SAGEConv blocks precede the final 64-channel graph projection.'
        extra_description = ('Each extra convolution has an independent Linear(3,128) density gate before LeakyReLU.' if scaled else 'Extra convolutions have no density gate.')
        extra_description += ' ' + dropout_description + ' The final 64-channel graph projection has no scaling or dropout.'
        initialization_description = 'Original base-model layers have identical initial weights and initial training RNG state across depths. Extra-gate initialization depends on depth; more dropout sites consume additional random draws.'
    lines = ['# GraphSAGE depth comparison', '',
             f'Completed {num_fits} fits. Depths: {depths}. Means and sample standard deviations are reported across seeds.', '',
             architecture_description, '', extra_description, '',
             initialization_description + ' Parameter counts differ. Training reuses the graph, features, split, epoch budget and optimizer; final evaluation disables dropout.', '',
             '| Layers | Input | Trainable parameters |', '|---:|---|---:|']
    for row in summary[['num_layers', 'input_features', 'num_parameters']].drop_duplicates().sort_values(['input_features', 'num_layers']).itertuples(index=False):
        lines.append(f'| {row.num_layers} | {row.input_features} | {row.num_parameters} |')
    for metric, label in [('dG_all', 'All nodes'), ('dG_test', 'Held-out nodes')]:
        lines += ['', f'## {label}', '',
                  '| Dataset | Graph | Input | ' + ' | '.join(f'{depth} layers' for depth in depths) + ' |',
                  '|---|---|---|' + '---:|' * len(depths)]
        wins = {depth: 0 for depth in depths}
        for (dataset, graph, mode), group in groups:
            indexed = group.set_index('num_layers').loc[depths]
            best = int(indexed[f'{metric}_mean'].idxmin())
            wins[best] += 1
            cells = []
            for depth in depths:
                row = indexed.loc[depth]
                deviation = row[f'{metric}_std']
                text = f"{row[f'{metric}_mean']:.5g} ± {deviation:.3g}" if np.isfinite(deviation) else f"{row[f'{metric}_mean']:.5g} (one seed)"
                cells.append(f'**{text}**' if depth == best else text)
            lines.append(f'| {dataset} | {graph} | {mode} | ' + ' | '.join(cells) + ' |')
        plot_depth_comparison(root, summary, depths, metric, label)
        lines += ['', f'Lowest mean counts by depth: {wins}. These descriptive rankings are not significance tests.', '']
    lines += ['Errors are not averaged across datasets because coordinate scales differ. Held-out nodes remain in the graph; their coordinates are excluded from training loss. Each dG independently fits orthogonal alignment.', '',
              'This compares achievable reconstruction under the fixed training budget, not separately tuned optimum performance for each depth. Changes can reflect optimization, graph propagation and parameter count. Training time includes contention from other GPU jobs and is not an isolated speed benchmark.', '',
              'See depth_summary.csv, paired_depth_deltas.csv, all_metrics.csv and each run\'s per-depth training curves. A negative paired delta favors that depth over depth 3.']
    (root / 'depth_comparison.md').write_text('\n'.join(lines) + '\n')



def compare_scaling_reference(root, results, reference_dir):
    """Compare matched fits across batches, keeping unchanged depths as controls."""
    root, reference_dir = Path(root), Path(reference_dir).resolve()
    results = with_dropout_defaults(results)
    if not results.architecture.eq('legacy').all():
        raise ValueError('Scaling-only historical comparison supports legacy architecture only; uniform changes the backbone and head')
    if not results.scale_extra_layers.eq(True).all():
        raise ValueError('Scaling comparison requires extra-layer scaling enabled in the new batch')
    old = with_dropout_defaults(pd.read_csv(reference_dir / 'all_metrics.csv'))
    if 'scale_extra_layers' not in old:
        old['scale_extra_layers'] = False
    if not old.scale_extra_layers.eq(False).all():
        raise ValueError('Reference must be a legacy batch without extra-layer scaling')
    keys = [column for column in FIXED if column != 'scale_extra_layers'] + ['seed', 'num_layers', 'in_channels']
    if old.duplicated(keys).any() or results.duplicated(keys).any():
        raise ValueError('Duplicate fits in scaling comparison')
    old_columns = keys + METRICS + ['num_parameters', 'run_dir']
    pairs = results.merge(old[old_columns], on=keys, suffixes=('', '_old'),
                          how='left', validate='one_to_one', indicator=True)
    if not pairs['_merge'].eq('both').all():
        raise ValueError('Missing matching legacy fit with the same data, seed and training settings')
    pairs = pairs.drop(columns='_merge')
    if not np.isfinite(pairs[[metric + '_old' for metric in METRICS]].to_numpy()).all():
        raise ValueError('Non-finite reference metrics')
    # Metrics alone omit the per-dataset K / E-ball settings; validate the saved
    # effective configuration too, before claiming that batches are comparable.
    for current_run, old_run in pairs[['run_dir', 'run_dir_old']].drop_duplicates().itertuples(index=False):
        current = yaml.safe_load((root / current_run / 'run_config.yaml').read_text())
        previous = yaml.safe_load((reference_dir / old_run / 'run_config.yaml').read_text())
        for section in ('task', 'graph', 'training'):
            if current[section] != previous[section]:
                raise ValueError(f'Mismatched {section}: {current_run} vs {old_run}')
    expected_increase = (pairs.num_layers - 3).clip(lower=0) * 512
    if not (pairs.num_parameters - pairs.num_parameters_old).eq(expected_increase).all():
        raise ValueError('Parameter change does not match one Linear(3,128) per extra layer')
    aggregates = {'seed_count': ('seed', 'nunique')}
    for metric in METRICS:
        delta = metric + '_delta'
        pairs[delta] = pairs[metric] - pairs[metric + '_old']
        aggregates.update({metric + '_old_mean': (metric + '_old', 'mean'),
                           metric + '_new_mean': (metric, 'mean'),
                           delta + '_mean': (delta, 'mean'),
                           delta + '_std': (delta, 'std')})
    group_keys = [column for column in FIXED if column != 'scale_extra_layers'] + ['num_layers']
    summary = pairs.groupby(group_keys, as_index=False).agg(**aggregates)
    pairs.to_csv(root / 'paired_scaling_deltas.csv', index=False)
    summary.to_csv(root / 'scaling_summary.csv', index=False)
    lines = ['# Added density scaling: paired comparison', '',
             f'Reference: `{reference_dir}`.', '',
             f'{len(pairs)} completed matching fits so far. New minus old dG: negative favors added scaling. Sample SD describes seed-paired differences.', '',
             'Dataset, seed, graph settings, input mode, split sizes, learning rate and epochs are matched. Depths 1–3 have unchanged architectures and are reproducibility controls. Separate GPU executions can differ numerically; rankings do not establish statistical significance.', '']
    for metric in ('dG_all', 'dG_test'):
        lines += [f'## {metric}', '',
                  '| Dataset | Graph | Depth | Seeds | Old mean | New mean | Paired difference ± SD |',
                  '|---|---|---:|---:|---:|---:|---:|']
        changed = summary[summary.num_layers > 3]
        for row in changed.to_dict('records'):
            deviation = row[metric + '_delta_std']
            sd = f'{deviation:.3g}' if np.isfinite(deviation) else 'NA (one seed)'
            lines.append(f"| {row['dataset']} | {row['graph']} | {row['num_layers']} | {row['seed_count']} | {row[metric + '_old_mean']:.6g} | {row[metric + '_new_mean']:.6g} | {row[metric + '_delta_mean']:.6g} ± {sd} |")
        controls = pairs[pairs.num_layers <= 3]
        if len(controls):
            lines += ['', f"Unchanged depths 1–3: maximum absolute per-fit {metric} difference = {controls[metric + '_delta'].abs().max():.6g}."]
    (root / 'scaling_comparison.md').write_text('\n'.join(lines) + '\n')
    return pairs, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('experiment_dir', type=Path)
    parser.add_argument('--depths', type=int, nargs='+', default=[1, 2, 3, 4, 5])
    parser.add_argument('--expected-runs', type=int)
    parser.add_argument('--reference-dir', type=Path, help='Completed legacy depth batch without extra-layer scaling')
    args = parser.parse_args()
    summarize(args.experiment_dir, args.depths, args.expected_runs, args.reference_dir)


if __name__ == '__main__':
    main()
