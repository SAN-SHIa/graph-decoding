"""Render saved results only; never selects hyperparameters or retrains."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def read(path):
    with path.open() as f: return list(csv.DictReader(f))


def main():
    p = argparse.ArgumentParser(); p.add_argument('output', type=Path); args = p.parse_args()
    root = args.output.resolve()
    completion = json.loads((root/'completion.json').read_text())
    if not completion['audit_passed'] or completion['smoke']:
        raise ValueError('Only complete audited non-smoke results may be rendered')
    coverage = read(root/'coverage.csv'); summary = read(root/'summary.csv')
    policies = ['random', 'fps', 'midpoint']
    labels = dict(random='Random', fps='FPS', midpoint='Midpoint FPS')
    colors = dict(random='#8C96A3', fps='#3179C6', midpoint='#13A891')
    plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['Helvetica Neue', 'DejaVu Sans'],
                         'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False,
                         'pdf.fonttype': 42, 'svg.fonttype': 'none'})
    fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.8), gridspec_kw={'width_ratios': [1, 1, 1.6]})
    budgets = sorted({int(r['budget']) for r in coverage})
    for ax, metric, title in zip(axes[:2], ['max_hops', 'mean_hops'], ['Maximum nearest-anchor distance', 'Mean nearest-anchor distance']):
        for policy in policies:
            y = [np.mean([float(r[metric]) for r in coverage if r['policy'] == policy and int(r['budget']) == b]) for b in budgets]
            ax.plot(budgets, y, 'o-', color=colors[policy], label=labels[policy], lw=1.8, ms=4)
        ax.set_xscale('log'); ax.set_xticks(budgets, [str(b) for b in budgets]); ax.minorticks_off()
        ax.set_xlabel('Anchor budget'); ax.set_ylabel('Graph hops (mean across conditions)')
        ax.set_title(title, fontsize=11); ax.grid(axis='y', alpha=.18)
    axes[0].legend(frameon=False, fontsize=9)
    lookup = {(r['dataset'], r['graph'], r['policy']): float(r['test_dG_mean']) for r in summary}
    conditions = list(dict.fromkeys((r['dataset'], r['graph']) for r in summary))
    changes = [(lookup[d, g, 'midpoint']/lookup[d, g, 'fps']-1)*100 for d, g in conditions]
    ax = axes[2]; y = np.arange(len(conditions))
    ax.barh(y, changes, color=[colors['midpoint'] if v < 0 else '#D68171' for v in changes], height=.7)
    ax.set_yticks(y, [d+' / '+('E-ball' if g == 'EBALL' else 'KNN') for d, g in conditions], fontsize=8)
    ax.invert_yaxis(); ax.axvline(0, color='#555555', lw=.7)
    ax.set_xlabel('Test dG change vs FPS (%)'); ax.set_title('Recovery with 500 anchors', fontsize=11)
    fig.suptitle('Midpoint backtracking: coverage and geometric recovery', fontsize=14, y=1.01)
    fig.text(.5, -.02, '10 datasets × 2 graphs × 3 seeds. Coverage uses graph hops; negative dG change is better. Shared seeded input-column order.', ha='center', fontsize=9)
    fig.tight_layout(w_pad=2)
    for ext in ('png', 'pdf', 'svg'):
        fig.savefig(root/f'overview.{ext}', dpi=180, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    paired = []
    for budget in budgets:
        groups = {}
        for r in coverage:
            if int(r['budget']) != budget: continue
            groups.setdefault((r['dataset'], r['graph'], r['seed']), {})[r['policy']] = r
        for baseline in ('random', 'fps'):
            for metric in ('max_hops', 'mean_hops'):
                differences = [float(v['midpoint'][metric])-float(v[baseline][metric]) for v in groups.values() if len(v) == 3]
                paired.append(dict(budget=budget, baseline=baseline, metric=metric, pairs=len(differences),
                    better=sum(d < -1e-12 for d in differences), tied=sum(abs(d) <= 1e-12 for d in differences),
                    worse=sum(d > 1e-12 for d in differences), mean_delta=float(np.mean(differences))))
    with (root/'coverage_paired.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(paired[0])); w.writeheader(); w.writerows(paired)
    overlap = []
    for folder in sorted(root.glob('*/seed*/*')):
        if not (folder/'midpoint/result.json').exists(): continue
        results = {p: json.loads((folder/p/'result.json').read_text()) for p in policies}
        sets = {}
        for policy in policies:
            with np.load(folder/policy/'positions.npz') as data: sets[policy] = set(data['anchor_nodes'].tolist())
        for baseline in ('random', 'fps'):
            same = sets['midpoint'] == sets[baseline]
            if same: assert results['midpoint']['position_sha256'] == results[baseline]['position_sha256']
            overlap.append(dict(dataset=results['midpoint']['dataset'], seed=results['midpoint']['seed'],
                graph=results['midpoint']['graph'], baseline=baseline,
                shared_anchors=len(sets['midpoint'] & sets[baseline]), same_set=same,
                same_input=results['midpoint']['position_sha256'] == results[baseline]['position_sha256']))
    with (root/'anchor_overlap.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(overlap[0])); w.writeheader(); w.writerows(overlap)
    print(json.dumps({'coverage_pairs': paired, 'overlap_mean': {b: float(np.mean([r['shared_anchors'] for r in overlap if r['baseline'] == b])) for b in ('random', 'fps')}}, indent=2))


if __name__ == '__main__': main()
