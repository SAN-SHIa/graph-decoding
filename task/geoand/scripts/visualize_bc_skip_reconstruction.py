"""Visualize BCSkip reconstructions against ground truth for every dataset.

Reads the aligned reconstructions saved by run_position_training
(training_{eball,knn}.npz) from a bc_skip experiment directory, regenerates
the ground-truth coordinates deterministically from the run seed, and plots
GT / E-ball / KNN panels in the style of utils/visualization.py.

Usage:
    .venv/bin/python tools/visualize_bc_skip_reconstruction.py \
        outputs/knn_eball_bc_skip_20260916_1757 [--seed 0] [--out DIR]
"""
import argparse
import glob
import os
import sys

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patheffects as PathEffects

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from geoand.evaluation.metrics import dG
from geoand.data.datasets import moon
from geoand.runtime.env import seed_everything
from geoand.data.datasets import get_dataset_by_name

DATASET_ORDER = ["moon", "circles", "spiral", "swissroll2d", "scurve2d",
                 "grid", "ring", "line", "wave", "adult"]


def configure_plot_fonts():
    plt.rcParams['font.family'] = 'serif'
    plt.rcParams['font.serif'] = ['Times New Roman', 'Liberation Serif', 'DejaVu Serif']


def regenerate_x(dataset, n, seed):
    """Same RNG sequence as main.prepare_data up to coordinate generation."""
    seed_everything(seed)
    if dataset.lower() == "moon":
        x, _ = moon(n)
    else:
        x, _ = get_dataset_by_name(dataset, n)
    return np.asarray(x, dtype=np.float64)


def display_limits(x, keep_percentile=97.0, min_keep_ratio=0.5):
    """Crop display box to the central mass of points (visualization.py style)."""
    n = len(x)
    center = np.median(x, axis=0)
    dists = np.linalg.norm(x - center, axis=1)
    thresh = np.percentile(dists, keep_percentile)
    keep = dists <= thresh
    if keep.sum() < max(10, int(min_keep_ratio * n)):
        thresh = np.percentile(dists, 95.0)
        keep = dists <= thresh
    kept = x[keep]
    min_xy, max_xy = kept.min(axis=0), kept.max(axis=0)
    pad = (max_xy - min_xy) * 0.05 + 1e-6
    return keep, (min_xy[0] - pad[0], max_xy[0] + pad[0]), (min_xy[1] - pad[1], max_xy[1] + pad[1])


def load_run(exp_dir, dataset, seed):
    pattern = os.path.join(exp_dir, f"main-{dataset}-seed{seed}-*")
    dirs = sorted(glob.glob(pattern))
    if not dirs:
        return None
    run_dir = dirs[-1]
    data = {}
    for tag in ("eball", "knn"):
        npz_path = os.path.join(run_dir, f"training_{tag}.npz")
        if os.path.exists(npz_path):
            data[tag] = dict(np.load(npz_path))
    metrics_path = os.path.join(run_dir, "metrics.csv")
    scores = {}
    if os.path.exists(metrics_path):
        import csv
        with open(metrics_path, newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                scores[row["graph"]] = float(row["dG_all"])
    return {"dir": run_dir, "npz": data, "scores": scores}


def scatter_panel(ax, xy, color, title, xlim, ylim, anchors=None):
    ax.scatter(xy[:, 0], xy[:, 1], c=color, s=10, rasterized=True)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_facecolor('#eeeeee')
    ax.set_xlim(xlim)
    ax.set_ylim(ylim)
    txt = ax.text(0.05, 0.05, title, color='k', fontsize=13, weight='bold',
                  transform=ax.transAxes)
    txt.set_path_effects([PathEffects.withStroke(linewidth=5, foreground='#eeeeee')])
    if anchors is not None:
        ax.scatter(anchors[:, 0], anchors[:, 1], s=42, marker='*', c='red',
                   zorder=3, rasterized=True)


def dataset_figure(x, run, dataset, out_dir):
    c = x[:, 0].argsort().argsort()
    keep, xlim, ylim = display_limits(x)
    anchors = run["npz"]["eball"]["landmark_nodes"]
    panels = [("Ground Truth", x, None, "")] if True else []
    fig, axes = plt.subplots(1, 1 + len(run["npz"]), figsize=(5 * (1 + len(run["npz"])), 4.4))
    axes = np.atleast_1d(axes)
    scatter_panel(axes[0], x[keep], c[keep], "Ground Truth", xlim, ylim, anchors=x[anchors])
    for i, tag in enumerate(("eball", "knn")):
        if tag not in run["npz"]:
            continue
        aligned = run["npz"][tag]["aligned"]
        label = "E-ball" if tag == "eball" else "KNN"
        score = run["scores"].get(tag.upper())
        scatter_panel(axes[1 + i], aligned[keep], c[keep],
                      f"BCSkip ({label})  $d_G = {score:.4f}$", xlim, ylim)
    configure_plot_fonts()
    fig.tight_layout()
    path = os.path.join(out_dir, f"{dataset}.png")
    fig.savefig(path, bbox_inches='tight', dpi=200)
    plt.close(fig)
    return path


def overview_figure(per_dataset, out_dir):
    columns = 1 + max(len(d["run"]["npz"]) for d in per_dataset)
    rows = len(per_dataset)
    fig, axes = plt.subplots(rows, columns, figsize=(3.4 * columns, 2.9 * rows), squeeze=False)
    for r, entry in enumerate(per_dataset):
        x, run, dataset = entry["x"], entry["run"], entry["dataset"]
        c = x[:, 0].argsort().argsort()
        keep, xlim, ylim = display_limits(x)
        anchors = run["npz"]["eball"]["landmark_nodes"]
        scatter_panel(axes[r][0], x[keep], c[keep], f"{dataset} · GT", xlim, ylim, anchors=x[anchors])
        for i, tag in enumerate(("eball", "knn")):
            aligned = run["npz"][tag]["aligned"]
            score = run["scores"].get(tag.upper())
            scatter_panel(axes[r][1 + i], aligned[keep], c[keep],
                          f"{dataset} · {'E-ball' if tag == 'eball' else 'KNN'}  {score:.4f}",
                          xlim, ylim)
        for j in range(1 + len(run["npz"]), columns):
            axes[r][j].axis('off')
    configure_plot_fonts()
    fig.tight_layout()
    path = os.path.join(out_dir, "bc_skip_reconstruction_overview.png")
    fig.savefig(path, bbox_inches='tight', dpi=150)
    plt.close(fig)
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment_dir")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default=None, help="Output directory (default: <exp>/reconstructions)")
    args = parser.parse_args()

    out_dir = args.out or os.path.join(args.experiment_dir, "reconstructions")
    os.makedirs(out_dir, exist_ok=True)

    per_dataset = []
    for dataset in DATASET_ORDER:
        run = load_run(args.experiment_dir, dataset, args.seed)
        if run is None or not run["npz"]:
            print(f"skip {dataset}: no bc_skip run for seed {args.seed}")
            continue
        n = 5000
        metrics_csv = os.path.join(run["dir"], "metrics.csv")
        import csv
        with open(metrics_csv, newline="", encoding="utf-8") as handle:
            n = int(next(csv.DictReader(handle))["n"])
        x = regenerate_x(dataset, n, args.seed)
        # The saved reconstruction is Procrustes-aligned to the original x;
        # recomputing dG must reproduce the logged score if x is exact.
        import torch
        aligned = run["npz"]["eball"]["aligned"]
        score = float(dG(torch.as_tensor(x, dtype=torch.float32),
                         torch.as_tensor(aligned, dtype=torch.float32)))
        logged = run["scores"].get("EBALL")
        if logged is not None and abs(score - logged) > 1e-3:
            raise SystemExit(f"{dataset}: regenerated x mismatch (dG {score:.6f} vs logged {logged:.6f})")
        print(f"{dataset}: dG check ok ({score:.6f})")
        path = dataset_figure(x, run, dataset, out_dir)
        print(f"  -> {path}")
        per_dataset.append({"x": x, "run": run, "dataset": dataset})

    if per_dataset:
        path = overview_figure(per_dataset, out_dir)
        print(f"overview -> {path}")


if __name__ == "__main__":
    main()
