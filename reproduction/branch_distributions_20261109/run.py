"""Replay saved GeoAnD checkpoints and plot additive coordinate branches."""
import argparse
import ast
import csv
import hashlib
import json
import shutil
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
from matplotlib.ticker import PercentFormatter
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.nn import SAGEConv

ROOT = Path(__file__).resolve().parents[2]
BATCH = ROOT / 'task/geoand/outputs/recovery_structural5_lr002_20260920_174242'
DATASETS = ['moon', 'circles', 'spiral', 'swissroll2d', 'scurve2d',
            'grid', 'ring', 'line', 'wave', 'adult']
COLORS = ['#71879C', '#A79A7F', '#8E849D']
LABELS = ['Density branch', 'Anchor branch', 'Output']
SERIES = ['main', 'anchor', 'sum']
TEXT_FONT = Path('/home/lirq/yanglei/.local/share/fonts/HelveticaNeue/HelveticaNeue-Regular.otf')
PALETTE_SOURCE = 'Muted slate blue / sand / mauve; user-requested low saturation'


def configure_fonts():
    font_manager.fontManager.addfont(str(TEXT_FONT))
    family = font_manager.FontProperties(fname=TEXT_FONT).get_name()
    plt.rcParams.update({'font.family': family, 'font.weight': 'normal',
                         'axes.titleweight': 'normal', 'axes.labelweight': 'normal',
                         'figure.titleweight': 'normal', 'font.monospace': ['Monaco'],
                         'pdf.fonttype': 42, 'ps.fonttype': 42})
    resolved = font_manager.findfont(font_manager.FontProperties(family=family, weight='normal'), fallback_to_default=False)
    if Path(resolved).resolve() != TEXT_FONT.resolve():
        raise ValueError(f'Unexpected text font: {resolved}')


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def frozen_model(batch):
    """Load only BCSkip from the batch's original source, without legacy imports."""
    source = batch / 'source_snapshot/src/utils/model.py'
    tree = ast.parse(source.read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'BCSkip')
    scope = dict(torch=torch, nn=nn, F=F, SAGEConv=SAGEConv)
    exec(compile(ast.Module(body=[cls], type_ignores=[]), str(source), 'exec'), scope)
    return scope['BCSkip'], source


def dg(target, prediction):
    u, _, vt = np.linalg.svd(target.T @ prediction)
    return float(np.square(target @ (u @ vt) - prediction).sum(1).mean())


def replay(batch, dataset, graph, seed, model_class, out):
    run = batch / 'runs' / f'{dataset}-seed{seed}'
    stem = run / 'bc_skip' / f'training_{graph.lower()}'
    checkpoint = torch.load(stem.with_suffix('.pt'), map_location='cpu', weights_only=True)
    assert checkpoint['architecture'] == 'bc_skip' and checkpoint['seed'] == seed
    model = model_class(checkpoint['landmarks'], output_dim=2)
    model.load_state_dict(checkpoint['model_state_dict'], strict=True)
    model.eval()
    with np.load(stem.with_suffix('.npz')) as z:
        data = Data(x=torch.from_numpy(z['structural_input']),
                    positions=torch.from_numpy(z['positions']),
                    edge_index=torch.from_numpy(z['edge_index']))
        saved_raw = z['reconstruction'].astype(np.float64)
        saved_aligned = z['aligned'].astype(np.float64)
        train = z['train_indices']
    captured = {}
    def hook(name):
        def capture(module, inputs, output):
            captured[name] = output.detach().cpu().numpy().copy()
        return capture
    handles = [model.output_mlp.register_forward_hook(hook('main')),
               model.position_skip.register_forward_hook(hook('anchor'))]
    with torch.inference_mode():
        raw = model(data).cpu().numpy()
    for handle in handles:
        handle.remove()
    # This equality uses the actual forward outputs, including float32 rounding.
    np.testing.assert_array_equal(captured['main'] + captured['anchor'], raw)
    np.testing.assert_allclose(raw, saved_raw, rtol=2e-4, atol=2e-5)
    main = captured['main'].astype(np.float64)
    anchor = captured['anchor'].astype(np.float64)
    # Recover the original figure's single rotation/reflection. Never align
    # the two branches separately, center them, or rescale them.
    u, _, vt = np.linalg.svd(saved_raw.T @ saved_aligned)
    rotation = u @ vt
    np.testing.assert_allclose(saved_raw @ rotation, saved_aligned, rtol=1e-8, atol=1e-8)
    np.testing.assert_allclose(main @ rotation + anchor @ rotation,
                               (main + anchor) @ rotation, rtol=1e-12, atol=1e-12)
    with np.load(run / 'shared_data.npz') as z:
        targets = z['targets'].astype(np.float64)
    test = np.ones(len(targets), dtype=bool)
    test[train] = False
    with (run / 'metrics.csv').open() as f:
        row = next(r for r in csv.DictReader(f)
                   if r['architecture'] == 'bc_skip' and r['graph'] == graph)
    errors = {}
    for name, mask in [('all', np.ones(len(test), dtype=bool)), ('test', test)]:
        value = dg(targets[mask], raw[mask].astype(np.float64))
        recorded = float(row[f'dG_{name}'])
        np.testing.assert_allclose(value, recorded, rtol=2e-4, atol=2e-5)
        errors[f'dG_{name}_replayed'] = value
        errors[f'dG_{name}_recorded'] = recorded
    np.savez_compressed(out / f'{dataset}_{graph.lower()}_branches.npz',
                        Y_main=main, Y_anchor=anchor, X_hat=raw,
                        Y_main_aligned=main @ rotation, Y_anchor_aligned=anchor @ rotation,
                        X_hat_aligned=raw @ rotation, rotation=rotation,
                        train_indices=train, test_indices=np.flatnonzero(test))
    audit = dict(dataset=dataset, graph=graph, seed=seed, nodes=len(raw),
                 sum_max_abs_error=float(np.max(abs(captured['main'] + captured['anchor'] - raw))),
                 replay_max_abs_error=float(np.max(abs(raw - saved_raw))),
                 checkpoint_sha256=digest(stem.with_suffix('.pt')),
                 input_sha256=digest(stem.with_suffix('.npz')), **errors)
    return dict(dataset=dataset, graph=graph, main=main, anchor=anchor, total=raw,
                rotation=rotation), audit


def histogram(ax, values, title, bins, counts, info):
    edges = np.histogram_bin_edges(np.concatenate(values), bins=bins)
    width = np.diff(edges)
    for index, (v, label, color) in enumerate(zip(values, LABELS, COLORS)):
        n, _ = np.histogram(v, edges)
        assert n.sum() == len(v)
        ax.bar(edges[:-1] + width * (.05 + .30 * index), n / len(v),
               width=width * .28, align='edge', color=color, label=label)
        for j, count in enumerate(n):
            counts.append(dict(**info, branch=SERIES[index], bin_left=edges[j],
                               bin_right=edges[j+1], count=int(count), fraction=float(count / len(v))))
    ax.set_title(title, fontsize=11, loc='left')
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.grid(axis='y', color='#dfe4ea', linewidth=.6)
    ax.set_axisbelow(True)
    ax.spines[['top', 'right']].set_visible(False)
    ax.tick_params(labelsize=8)
    ax.set_xlabel('Coordinate value' if info['dimension'] != 'norm' else 'Vector magnitude', fontsize=9)
    ax.set_ylabel('Nodes (%)', fontsize=9)


def save(fig, path):
    fig.savefig(path.with_suffix('.png'), dpi=160, facecolor='white')
    fig.savefig(path.with_suffix('.pdf'), facecolor='white')
    plt.close(fig)


def draw(cases, out, seed, bins):
    counts, stats = [], []
    configure_fonts()
    for frame in ['raw', 'aligned']:
        for graph in ['EBALL', 'KNN']:
            group = [c for c in cases if c['graph'] == graph]
            fig, axes = plt.subplots(len(group), 2, figsize=(12, 2.15 * len(group) + 1), squeeze=False)
            for i, case in enumerate(group):
                transform = np.eye(2) if frame == 'raw' else case['rotation']
                a, b = case['main'] @ transform, case['anchor'] @ transform
                total = case['total'].astype(np.float64) @ transform
                detail, da = plt.subplots(1, 3, figsize=(14, 3.7))
                for dim, label in enumerate(['x', 'y', 'norm']):
                    values = [v[:, dim] if dim < 2 else np.linalg.norm(v, axis=1) for v in [a, b, total]]
                    info = dict(dataset=case['dataset'], graph=graph, seed=seed, frame=frame, dimension=label)
                    histogram(da[dim], values, label if dim < 2 else 'Vector magnitude', bins, counts, info)
                    if dim < 2:
                        histogram(axes[i, dim], values, f"{case['dataset']}  /  {label}", bins, [], info)
                    for branch, v in zip(SERIES, values):
                        stats.append(dict(**info, branch=branch, n=len(v), mean=float(v.mean()),
                                          std=float(v.std()), min=float(v.min()), max=float(v.max()),
                                          p05=float(np.quantile(v, .05)), median=float(np.median(v)),
                                          p95=float(np.quantile(v, .95)), rms=float(np.sqrt(np.mean(v*v)))))
                da[0].legend(frameon=False, fontsize=10)
                detail.suptitle(f"GeoAnD | {case['dataset']} | {graph} | seed {seed} | {frame} branches + sum", fontsize=13)
                detail.tight_layout(rect=(0, 0, 1, .92))
                save(detail, out / f"{case['dataset']}_{graph.lower()}_{frame}")
            axes[0, 0].legend(frameon=False, fontsize=10)
            fig.suptitle(f'GeoAnD branches + final sum | {graph} | seed {seed} | {frame}\n'
                         f'All nodes; {bins} shared bins per panel; full value range', fontsize=14, y=.995)
            fig.tight_layout(rect=(0, 0, 1, .965), h_pad=1.3)
            save(fig, out / f'overview_{graph.lower()}_{frame}')
    return counts, stats


def write_csv(path, rows):
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--batch', type=Path, default=BATCH)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--datasets', nargs='+', choices=DATASETS, default=DATASETS)
    parser.add_argument('--bins', type=int, default=40)
    parser.add_argument('--replot-from', type=Path, help='Reuse a completed branch extraction without inference')
    args = parser.parse_args()
    if args.bins < 2:
        parser.error('--bins must be >= 2')
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    model_class, source = frozen_model(args.batch)
    cases, audits = [], []
    if args.replot_from:
        previous = json.loads((args.replot_from / 'completion.json').read_text())
        if not previous['complete'] or previous['seed'] != args.seed or Path(previous['batch']) != args.batch.resolve():
            raise ValueError('Cached extraction must match the completed batch and seed')
        with (args.replot_from / 'audit.csv').open() as f:
            cached_audits = {(r['dataset'], r['graph']): r for r in csv.DictReader(f)}
    for dataset in args.datasets:
        for graph in ['EBALL', 'KNN']:
            if args.replot_from:
                path = args.replot_from / f'{dataset}_{graph.lower()}_branches.npz'
                with np.load(path) as z:
                    np.testing.assert_array_equal(z['Y_main'].astype(np.float32) + z['Y_anchor'].astype(np.float32), z['X_hat'])
                    for key in ['Y_main', 'Y_anchor', 'X_hat']:
                        assert np.isfinite(z[key]).all()
                        np.testing.assert_allclose(z[key] @ z['rotation'], z[key + '_aligned'], rtol=1e-12, atol=1e-12)
                    case = dict(dataset=dataset, graph=graph, main=z['Y_main'], anchor=z['Y_anchor'],
                                total=z['X_hat'], rotation=z['rotation'])
                audit = cached_audits[dataset, graph]
                shutil.copy2(path, out / path.name)
            else:
                case, audit = replay(args.batch, dataset, graph, args.seed, model_class, out)
            cases.append(case)
            audits.append(audit)
            print(f"{dataset}/{graph}: replay max error={float(audit['replay_max_abs_error']):.3g}; "
                  f"sum error={float(audit['sum_max_abs_error']):.3g}", flush=True)
    counts, stats = draw(cases, out, args.seed, args.bins)
    for name, rows in [('audit', audits), ('histogram_bins', counts), ('distribution_stats', stats)]:
        write_csv(out / f'{name}.csv', rows)
    (out / 'completion.json').write_text(json.dumps(dict(
        complete=True, cases=len(cases), seed=args.seed, bins=args.bins, batch=str(args.batch.resolve()),
        plot_type='grouped histogram; shared bin edges per panel; node fractions',
        frozen_model=str(source), frozen_model_sha256=digest(source), script_sha256=digest(Path(__file__)),
        torch=torch.__version__, numpy=np.__version__, device='cpu',
        mode='cached branch replot' if args.replot_from else 'saved checkpoint inference replay; no retraining',
        replot_source=str(args.replot_from.resolve()) if args.replot_from else None,
        style=dict(language='English', text_font='Helvetica Neue Regular', text_font_file=str(TEXT_FONT),
                   text_font_sha256=digest(TEXT_FONT), code_font='Monaco', code_text_in_charts=False,
                   palette_source=PALETTE_SOURCE, colors=dict(zip(SERIES, COLORS))),
        replay_rtol=2e-4, replay_atol=2e-5), indent=2))
    note = ('# GeoAnD branch distributions\n\n'
            'Replayed original checkpoints and saved graph/features using the frozen BCSkip class. '
            'No retraining. All nodes, including train and test; seed fixed in advance. '
            'Slate blue (#71879C) = Y_main (Density branch); sand (#A79A7F) = Y_anchor; '
            'mauve (#8E849D) = X_hat (node-wise sum). '
            'The final magnitude is norm(Y_main + Y_anchor), not the sum of norms. '
            'Grouped histograms show node fractions per shared bin, over the full observed range. '
            'No observed values are discarded, centered or rescaled.\n\n'
            'raw: actual model outputs. aligned: apply the same original figure rotation/reflection '
            'to both branches, preserving their sum. This alignment is for visualization only. '
            'Branch magnitudes depend on the learned decomposition and are not causal importance scores.\n\n'
            'overview_*: all datasets, x/y separately. Per-dataset figures additionally show vector norms. '
            '*_branches.npz: node-level arrays, rotation and split indices. '
            'distribution_stats.csv: population statistics across nodes. '
            'histogram_bins.csv: bin edges, counts and node fractions. '
            'audit.csv: saved-output and dG replay checks.\n')
    (out / 'README.md').write_text(note)
    links = ['<html><head><meta charset="utf-8"><title>GeoAnD branch distributions</title>',
             '<style>body{font-family:"Helvetica Neue",sans-serif;font-weight:400;max-width:1200px;margin:auto}'
             'h1,h2{font-weight:400}code,pre{font-family:Monaco,monospace}</style></head><body>',
             '<h1>GeoAnD branches + final sum</h1><p>Slate blue: Density branch. Sand: Anchor branch. '
             'Mauve: Final sum. All nodes; seed '
             f'{args.seed}. Shared bins; node percentage on the vertical axis.</p>']
    for case in cases:
        title = f"{case['dataset']}_{case['graph'].lower()}"
        links.append(f'<h2>{title}</h2>')
        for frame in ['raw', 'aligned']:
            name = f'{title}_{frame}'
            links.append(f'<p>{frame} · <a href="{name}.pdf">PDF</a></p><img src="{name}.png" style="width:100%">')
    (out / 'index.html').write_text('\n'.join(links) + '</body></html>')
    print(f'Completed: {out}', flush=True)


if __name__ == '__main__':
    main()
