"""Plot saved five-method reconstructions using the BCSkip figure style.

Example: .venv/bin/python tools/visualize_recovery_comparison.py outputs/BATCH --seed 0
No training, coordinate regeneration, rescaling, or additional alignment occurs.
"""
import argparse
import csv
import html
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patheffects as effects
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
from visualize_bc_skip_reconstruction import configure_plot_fonts, display_limits

DATASETS = ['moon','circles','spiral','swissroll2d','scurve2d','grid','ring','line','wave','adult']
METHODS = ['uniform','bc_skip','gat','proposed','gin']
LABELS = {'uniform':'ScaleGNN','bc_skip':'GeoAnD','gat':'GAT','proposed':'Proposed (ICML 2023)','gin':'GIN'}


def dg(x, y):
    u, _, vt = np.linalg.svd(x.T @ y)
    return np.square(x @ (u @ vt)-y).sum(axis=1).mean()


def load_case(batch, dataset, seed, audit):
    run = batch/'runs'/f'{dataset}-seed{seed}'
    with np.load(run/'shared_data.npz') as saved:
        x = saved['targets'].astype(np.float64)
        train = saved['train_indices']
    test = np.ones(len(x), dtype=bool); test[train] = False
    with (run/'metrics.csv').open() as f:
        rows = {(r['graph'],r['architecture']):r for r in csv.DictReader(f)}
    unsupported = {(r['graph'],r['architecture']):r['reason'] for r in json.loads((run/'unsupported.json').read_text())} if (run/'unsupported.json').exists() else {}
    reconstructions = {}
    for graph in ['EBALL','KNN']:
        for method in METHODS:
            key = (graph,method)
            if key not in rows:
                if key not in unsupported:
                    raise ValueError(f'Missing result: {dataset}/{graph}/{method}')
                continue
            with np.load(run/method/f'aligned_{graph.lower()}.npz') as saved:
                xy = saved['aligned'].astype(np.float64)
            if xy.shape != x.shape or not np.isfinite(xy).all():
                raise ValueError(f'Invalid reconstruction: {dataset}/{key}')
            for metric, indices in [('dG_all',slice(None)),('dG_test',test)]:
                calculated = float(dg(x[indices],xy[indices]))
                recorded = float(rows[key][metric])
                if not np.isclose(calculated,recorded,rtol=2e-4,atol=2e-5):
                    raise ValueError(f'Metric mismatch: {dataset}/{key}/{metric}: {calculated} vs {recorded}')
                audit.append(dict(dataset=dataset,seed=seed,graph=graph,method=method,metric=metric,recorded=recorded,recomputed=calculated))
            reconstructions[key] = xy
    return dict(dataset=dataset, x=x, rows=rows, reconstructions=reconstructions, unsupported=unsupported)


def square_limits(xlim, ylim):
    # Equal-sized panel boxes without distorting geometry or hiding collapsed axes.
    cx, cy = np.mean(xlim), np.mean(ylim)
    half = max(xlim[1]-xlim[0], ylim[1]-ylim[0])/2
    return (cx-half,cx+half),(cy-half,cy+half)


def full_limits(xy):
    lo, hi = xy.min(axis=0),xy.max(axis=0)
    pad = np.maximum((hi-lo)*.05,1e-6)
    return (lo[0]-pad[0],hi[0]+pad[0]),(lo[1]-pad[1],hi[1]+pad[1])


def draw_row(axes, case, graph, mode, compact=False):
    x = case['x']; colors = x[:,0].argsort().argsort()
    keep, xlim, ylim = display_limits(x)
    subset = keep if mode=='shared' else np.ones(len(x),dtype=bool)
    for column, method in enumerate([None]+METHODS):
        ax = axes[column]
        ax.set_facecolor('#eeeeee'); ax.set_xticks([]); ax.set_yticks([])
        label = 'Ground Truth' if method is None else LABELS[method]
        if method is not None and (graph,method) not in case['reconstructions']:
            ax.text(.5,.5,'Unsupported\nDisconnected graph',ha='center',va='center',transform=ax.transAxes,fontsize=11)
            ax.set_title(label,fontsize=12)
            continue
        xy = x if method is None else case['reconstructions'][(graph,method)]
        limits = square_limits(xlim,ylim) if mode=='shared' else square_limits(*full_limits(xy))
        ax.scatter(xy[subset,0],xy[subset,1],c=colors[subset],cmap='viridis',vmin=0,vmax=len(x)-1,s=3 if compact else 5,rasterized=True,linewidths=0)
        ax.set_xlim(limits[0]); ax.set_ylim(limits[1]); ax.set_aspect('equal',adjustable='box')
        ax.set_title(label,fontsize=11 if compact else 12)
        if method is not None:
            metrics = case['rows'][(graph,method)]
            label = f"$d_G$ all={float(metrics['dG_all']):.3g}\ntest={float(metrics['dG_test']):.3g}"
            text = ax.text(.035,.035,label,transform=ax.transAxes,fontsize=9 if compact else 10,va='bottom')
            text.set_path_effects([effects.withStroke(linewidth=3,foreground='#eeeeee')])
        if mode=='shared':
            shown = xy[subset]
            outside = ((shown[:,0]<limits[0][0]) | (shown[:,0]>limits[0][1]) | (shown[:,1]<limits[1][0]) | (shown[:,1]>limits[1][1])).sum()
            ax.set_xlabel(f'Outside view: {outside}/{len(shown)} ({outside/len(shown):.1%})',fontsize=8)
        else:
            ax.set_xlabel(f"Full extent: x={np.ptp(xy[:,0]):.3g}, y={np.ptp(xy[:,1]):.3g}",fontsize=8)
    axes[0].set_ylabel(f"{case['dataset']} / {'E-ball' if graph=='EBALL' else 'KNN'}",fontsize=11)


def save_figure(cases, graphs, mode, path, seed, overview=False):
    nrows = len(cases)*len(graphs)
    fig, axes = plt.subplots(nrows,6,figsize=(21,3.3*nrows+.8),squeeze=False)
    for index,(case,graph) in enumerate((case,graph) for case in cases for graph in graphs):
        draw_row(axes[index],case,graph,mode,compact=overview)
    description = 'Shared GT limits; same central 97% GT-node subset in every panel' if mode=='shared' else 'Independent panel limits; ALL nodes; compare extent labels for absolute scale'
    fig.suptitle(f'Reconstruction comparison | seed {seed} | Adam lr=0.002 | 100 steps\n{description}',fontsize=15,y=.997)
    fig.tight_layout(rect=(0,0,1,1-.6/(3.3*nrows+.8)),h_pad=2,w_pad=1.1)
    for extension in ('png','pdf'):
        fig.savefig(path.with_suffix('.'+extension),dpi=150 if overview else 200,bbox_inches='tight')
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('experiment_dir',type=Path)
    parser.add_argument('--seed',type=int,default=0)
    parser.add_argument('--out',type=Path)
    args = parser.parse_args()
    batch = args.experiment_dir.resolve()
    protocol = json.loads((batch/'batch_protocol.json').read_text())
    if protocol.get('protocol_version')!='structural5_lr002_v2':
        raise ValueError('This figure labels the structural5_lr002_v2 protocol; select its batch')
    out = args.out or batch/'reconstruction_comparison'/f'seed{args.seed}'
    out.mkdir(parents=True,exist_ok=True)
    # Remove obsolete plots from an earlier rendering that included clusters.
    for mode in ('shared', 'full'):
        for extension in ('png', 'pdf'):
            (out/f'clusters_{mode}.{extension}').unlink(missing_ok=True)
    configure_plot_fonts()
    # Choose an installed family once to avoid repeated missing-font warnings.
    from matplotlib.font_manager import fontManager
    installed = {f.name for f in fontManager.ttflist}
    plt.rcParams['font.serif'] = [f for f in ['Times New Roman','Liberation Serif','DejaVu Serif'] if f in installed]
    audit=[]; cases=[]
    for dataset in DATASETS:
        case=load_case(batch,dataset,args.seed,audit); cases.append(case)
        for mode in ['shared','full']:
            save_figure([case],['EBALL','KNN'],mode,out/f'{dataset}_{mode}',args.seed)
        print(f'{dataset}: verified saved targets/reconstructions and all/test dG; plotted both ranges',flush=True)
    for graph in ['EBALL','KNN']:
        for mode in ['shared','full']:
            save_figure(cases,[graph],mode,out/f'overview_{graph.lower()}_{mode}',args.seed,overview=True)
    with (out/'metric_verification.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(audit[0])); writer.writeheader(); writer.writerows(audit)
    note='Saved aligned coordinates; no additional rotation, centering or rescaling. Colors identify the same nodes by ground-truth x-coordinate rank. Scores use all nodes / held-out nodes without visualization cropping. Shared view uses the same central 97% GT-node subset and GT limits; outside-view counts are shown. Full view shows every node with independent axis limits and coordinate extents. Seed 0 is fixed in advance, not selected by performance.'
    note += ' The clusters dataset is omitted from visualization because GeoAnD requires a connected graph; experimental records are retained.'
    if args.seed!=0:
        note=note.replace('Seed 0 is fixed in advance, not selected by performance.',f'Selected seed: {args.seed}.')
    links=['<html><head><meta charset="utf-8"><title>Recovery comparison</title></head><body style="font-family:serif;max-width:1600px;margin:auto">',f'<h1>Five-method reconstruction comparison — seed {args.seed}</h1>',f'<p>{html.escape(note)}</p>']
    for dataset in DATASETS:
        links.append(f'<h2>{dataset}</h2>')
        for mode in ['shared','full']:
            name=f'{dataset}_{mode}'
            links.append(f'<h3>{mode}</h3><a href="{name}.pdf">PDF</a><a href="{name}.png"><img src="{name}.png" style="width:100%"></a>')
    links.append('<h2>Overviews</h2>')
    for graph in ['eball','knn']:
        for mode in ['shared','full']:
            name=f'overview_{graph}_{mode}'
            links.append(f'<p><a href="{name}.png">{name} PNG</a> · <a href="{name}.pdf">PDF</a></p>')
    links.append('</body></html>')
    (out/'index.html').write_text('\n'.join(links))
    (out/'README.md').write_text(f'# Reconstruction comparison — seed {args.seed}\n\n{note}\n\n{2 * (2 * len(DATASETS) + 4) + 3} files: {2 * len(DATASETS) + 4} PNG/PDF pairs, metric verification CSV, plus this README and HTML index.\n')
    print(f'Output: {out}',flush=True)


if __name__=='__main__':
    main()
