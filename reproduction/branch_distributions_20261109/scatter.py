"""Plot saved additive branches under the original shared orthogonal transform."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.ticker import MaxNLocator
import numpy as np

from run import ROOT, DATASETS, COLORS, LABELS, configure_fonts, digest, write_csv


def load_case(source, batch, dataset, graph, seed, output, include_gt=False):
    path = source / f'{dataset}_{graph.lower()}_branches.npz'
    with np.load(path) as z:
        rotation = z['rotation']
        raw = [z[k].astype(np.float64) for k in ['Y_main', 'Y_anchor', 'X_hat']]
        aligned = [v @ rotation for v in raw]
        np.testing.assert_allclose(rotation.T @ rotation, np.eye(2), atol=1e-12)
        np.testing.assert_array_equal(raw[0].astype(np.float32) + raw[1].astype(np.float32),
                                      raw[2].astype(np.float32))
        for a, key in zip(aligned, ['Y_main_aligned', 'Y_anchor_aligned', 'X_hat_aligned']):
            np.testing.assert_allclose(a, z[key], rtol=1e-12, atol=1e-12)
    run = batch / 'runs' / f'{dataset}-seed{seed}'
    with np.load(run / 'shared_data.npz') as z:
        target = z['targets']
    with np.load(run / 'bc_skip' / f'aligned_{graph.lower()}.npz') as z:
        historical = z['aligned']
    assert all(v.shape == target.shape and np.isfinite(v).all() for v in aligned)
    # Replayed CPU output differs slightly from the original GPU output.
    np.testing.assert_allclose(aligned[2], historical, rtol=2e-4, atol=2e-5)
    sum_error = float(np.max(abs(aligned[0] + aligned[1] - aligned[2])))
    np.testing.assert_allclose(aligned[0] + aligned[1], aligned[2], rtol=2e-6, atol=2e-6)
    # Stable colors identify the SAME node across all panels, as in the original figure.
    order = np.argsort(target[:, 0], kind='stable')
    rank = np.empty(len(order), dtype=float)
    rank[order] = np.linspace(0, 1, len(order))
    displayed = [target] + aligned if include_gt else aligned
    union = np.concatenate(displayed + [np.zeros((1, 2))])
    lo, hi = union.min(0), union.max(0)
    center = (lo + hi) / 2
    half = max(float(np.max(hi - lo)) * .55, 1e-6)
    limits = [(float(c-half), float(c+half)) for c in center]
    for v in displayed:
        assert np.all((v >= np.array([r[0] for r in limits])) &
                      (v <= np.array([r[1] for r in limits])))
    np.savez_compressed(output / f'{dataset}_{graph.lower()}_scatter.npz',
                        Y_main=aligned[0], Y_anchor=aligned[1], X_hat=aligned[2],
                        rotation=rotation, node_color=rank, axis_limits=np.array(limits),
                        ground_truth=target)
    audit = dict(dataset=dataset, graph=graph, seed=seed, nodes=len(target),
                 aligned_sum_max_abs_error=sum_error,
                 historical_final_max_abs_error=float(np.max(abs(aligned[2]-historical))),
                 source_sha256=digest(path), ground_truth_sha256=digest(run / 'shared_data.npz'),
                 x_min=limits[0][0], x_max=limits[0][1],
                 y_min=limits[1][0], y_max=limits[1][1])
    return dict(dataset=dataset, graph=graph, xy=displayed, colors=rank, limits=limits,
                include_gt=include_gt), audit


def draw_row(axes, case, compact=False):
    labels = ['Ground Truth'] + LABELS if case['include_gt'] else LABELS
    accents = ['#374151'] + COLORS if case['include_gt'] else COLORS
    for ax, xy, title, accent in zip(axes, case['xy'], labels, accents):
        points = ax.scatter(xy[:, 0], xy[:, 1], c=case['colors'], cmap='viridis',
                            norm=Normalize(0, 1), s=2.5 if compact else 5,
                            linewidths=0, rasterized=True)
        ax.axhline(0, color='#aeb6bf', linewidth=.6, zorder=0)
        ax.axvline(0, color='#aeb6bf', linewidth=.6, zorder=0)
        ax.set_xlim(case['limits'][0]); ax.set_ylim(case['limits'][1])
        ax.set_aspect('equal', adjustable='box')
        ax.set_title(title, color=accent, fontsize=11 if compact else 13)
        ax.set_xlabel('x', fontsize=10)
        ax.set_ylabel('y', fontsize=10)
        ax.spines[['top', 'right']].set_visible(False)
        ax.tick_params(labelsize=8)
        ax.xaxis.set_major_locator(MaxNLocator(4))
        ax.yaxis.set_major_locator(MaxNLocator(4))
    if compact:
        axes[0].set_ylabel(case['dataset'] + '\ny', fontsize=11)
    return points


def plot(cases, out, name, seed, overview=False):
    columns = 4 if cases[0]['include_gt'] else 3
    fig, axes = plt.subplots(len(cases), columns, figsize=(4.5*columns, 3.65*len(cases)+1), squeeze=False,
                             layout='constrained')
    for row, case in zip(axes, cases):
        points = draw_row(row, case, compact=overview)
    graph = 'E-ball' if cases[0]['graph'] == 'EBALL' else 'KNN'
    subject = '10 datasets' if overview else cases[0]['dataset']
    fig.suptitle(f'GeoAnD | {subject} | {graph} | seed {seed}\n'
                 'Branches aligned to ground truth; shared axes within each row; all nodes', fontsize=14)
    bar = fig.colorbar(points, ax=axes.ravel().tolist(), orientation='horizontal',
                       fraction=.022 if overview else .055, pad=.045, aspect=55, shrink=.6)
    bar.set_label('Node identity: ground-truth x rank', fontsize=10)
    bar.set_ticks([0, .5, 1]); bar.set_ticklabels(['0%', '50%', '100%'])
    for extension in ['png', 'pdf']:
        fig.savefig(out / f'{name}.{extension}', dpi=180, facecolor='white')
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=ROOT / 'task/geoand/outputs/branch_distributions_contrast_hist_seed0_20261109')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--include-ground-truth', action='store_true')
    args = parser.parse_args()
    manifest = json.loads((args.source / 'completion.json').read_text())
    assert manifest['complete']
    batch, seed = Path(manifest['batch']), manifest['seed']
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    configure_fonts()
    cases, audits = [], []
    for dataset in DATASETS:
        for graph in ['EBALL', 'KNN']:
            case, audit = load_case(args.source, batch, dataset, graph, seed, out, args.include_ground_truth)
            cases.append(case); audits.append(audit)
            plot([case], out, f'{dataset}_{graph.lower()}', seed)
            print(f'{dataset}/{graph}: shared transform and sum verified; plotted', flush=True)
    for graph in ['EBALL', 'KNN']:
        plot([c for c in cases if c['graph'] == graph], out, f'overview_{graph.lower()}', seed, True)
    write_csv(out / 'audit.csv', audits)
    note = ('# GeoAnD shared-transform branch scatter plots\n\n'
            'Output columns: Density branch, Anchor branch, Output. Each uses the SAME saved '
            'orthogonal transform as the original final-coordinate figure. No separate alignment, '
            'centering, scaling or node filtering. Axes have equal aspect and identical limits within '
            'each dataset/graph row, covering every point and the origin.\n\n'
            'Point color encodes the same node identity (stable ground-truth x rank) in all panels. '
            'It is not a branch label or a predicted class. Blue/orange/purple headings identify the '
            'three outputs. Colors and the historical transform use targets for visualization only. '
            'Branch panels are additive components, not independently trained reconstructions.\n\n'
            'The sum is verified before and after alignment, allowing float32 addition roundoff. '
            'Final coordinates are checked against the original saved figure. '
            'Each *_scatter.npz stores the plotted points, rotation, colors and limits.\n')
    (out / 'README.md').write_text(note)
    if args.include_ground_truth:
        with (out / 'README.md').open('a') as f:
            f.write('\nGround Truth is the leftmost fourth column, using original saved targets unchanged. '
                    'The three outputs are already aligned to this target frame; do not apply their '
                    'rotation to ground truth again. Axis bounds include ground truth and all outputs.\n')
    html = ['<html><head><meta charset="utf-8"><title>GeoAnD branch scatter plots</title>',
            '<style>body{font-family:"Helvetica Neue",sans-serif;max-width:1500px;margin:auto}'
            'h1,h2{font-weight:400}code,pre{font-family:Monaco,monospace}img{width:100%}</style></head><body>',
            '<h1>GeoAnD: shared-transform branch scatter plots</h1>',
            '<p>Same transform and axis limits in each row. The same node has the same point color '
            'in every panel. All nodes are shown.</p>']
    for graph in ['eball', 'knn']:
        html.append(f'<p><a href="overview_{graph}.pdf">{graph.upper()} overview PDF</a></p>')
    for c in cases:
        name = f"{c['dataset']}_{c['graph'].lower()}"
        html.append(f'<h2>{name}</h2><a href="{name}.pdf">PDF</a><img src="{name}.png">')
    (out / 'index.html').write_text('\n'.join(html) + '</body></html>')
    (out / 'completion.json').write_text(json.dumps(dict(complete=True, cases=len(cases), seed=seed,
        source=str(args.source.resolve()), source_manifest_sha256=digest(args.source / 'completion.json'),
        script_sha256=digest(Path(__file__)), batch=str(batch),
        transform='original shared orthogonal transform; no translation or scaling',
        include_ground_truth=args.include_ground_truth,
        columns=(['Ground Truth'] if args.include_ground_truth else []) + LABELS,
        node_colors='viridis; stable ground-truth x rank; shared between branches',
        text_font='Helvetica Neue Regular', language='English'), indent=2))
    print(f'Completed: {out}', flush=True)


if __name__ == '__main__':
    main()
