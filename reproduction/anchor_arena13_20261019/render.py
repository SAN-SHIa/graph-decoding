"""Render the 13 fresh anchor rules using the installed arena-chart renderer.

Run with /home/lirq/yanglei/.codex/skill-runtimes/arena-chart/bin/python.
Only validation measures enter the charts and Pareto calculations.
"""
import argparse
import csv
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
from matplotlib.text import Annotation, Text
from matplotlib.ticker import FixedFormatter, FuncFormatter, MaxNLocator
from matplotlib.transforms import Bbox
import numpy as np
from PIL import Image


PROJECT = Path(__file__).resolve().parents[2]
SKILL = Path("/home/lirq/yanglei/.codex/skills/arena-chart")
GEOMETRY = PROJECT / "task/geoand/outputs/anchor_power13_geometry_20261019"
DOWNSTREAM = PROJECT / "task/downstream_task/outputs/anchor_power13_downstream_20261019"
OUT = PROJECT / "task/geoand/outputs/anchor_arena13_helvetica_20261019"
TEXT_FONT = Path("/home/lirq/yanglei/.local/share/fonts/HelveticaNeue/HelveticaNeue-Regular.otf")
sys.path.insert(0, str(PROJECT / "task/downstream_task/anchor_ratio"))
from budget_rules import SQRT_POWER_POLICIES as POLICIES, LABELS, count_for

spec = importlib.util.spec_from_file_location("arena_chart_renderer", SKILL / "scripts/render.py")
arena = importlib.util.module_from_spec(spec)
spec.loader.exec_module(arena)

DATASETS = ["Cora", "CiteSeer", "PubMed", "Photo"]
# Stable rule colors from the existing 13-rule figures.
COLORS = dict(zip(POLICIES, [
    "#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#56B4E9", "#6A3D9A",
    "#A6761D", "#E31A1C", "#66A61E", "#17BECF", "#E7298A", "#666666"]))
FORMULAS = {
    p: (r"$\lceil\sqrt{N}\rceil$" if p == "sqrt1" else
        r"$\lceil " + p[4:] + r"\sqrt{N}\rceil$") if p.startswith("sqrt") else
        r"$\lceil N^{" + p[5:].replace("_", "/") + r"}\rceil$" for p in POLICIES}
BG, INK, FRONTIER = "#fbfaf7", "#3b3834", "#02b633"
SOURCES = set()


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path):
    SOURCES.add(path)
    return json.loads(path.read_text())


def read_csv(path):
    SOURCES.add(path)
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def close(a, b):
    np.testing.assert_allclose(a, b, rtol=1e-10, atol=1e-12)


def audit_geometry():
    config = read_json(GEOMETRY / "config.json")
    status = read_json(GEOMETRY / "status.json")
    previous_audit = read_json(GEOMETRY / "fresh_audit.json")
    assert status["status"] == "complete" and status["fresh_fits"] == 780
    assert previous_audit["passed"] and previous_audit["checked_fits"] == 780
    assert set(config["policies"]) == set(POLICIES) and config["seeds"] == [0, 1, 2]
    summary = read_csv(GEOMETRY / "validation_summary.csv")
    assert len(summary) == 260
    keys = [(r["dataset"], r["graph"], r["policy"]) for r in summary]
    assert len(set(keys)) == len(keys)
    conditions = sorted({(r["dataset"], r["graph"]) for r in summary})
    assert len(conditions) == 20
    assert len({dataset for dataset, _ in conditions}) == 10
    run_identity, measurements = {}, []
    for row in summary:
        dataset, graph, policy = row["dataset"], row["graph"], row["policy"]
        n, m = int(row["nodes"]), int(row["anchors"])
        assert m == count_for(policy, n)
        batch = []
        for seed in config["seeds"]:
            path = GEOMETRY / dataset / f"seed{seed}" / graph / policy / "result.json"
            result = read_json(path)
            assert result["experiment_id"] == config["experiment_id"]
            assert (result["dataset"], result["graph"], result["seed"], result["policy"]) == (
                dataset, graph, seed, policy)
            assert result["epochs"] == 100 and result["anchors"] == m and result["nodes"] == n
            np.testing.assert_array_equal(result["anchor_nodes"],
                                          np.random.RandomState(seed).choice(n, m, replace=False))
            identity = tuple(result[k] for k in ["graph_sha256", "split_sha256", "coordinates_sha256"])
            key = dataset, graph, seed
            assert run_identity.setdefault(key, identity) == identity
            batch.append(result["val_dG"])
        close([np.mean(batch), np.std(batch, ddof=1)],
              [float(row["val_dG_mean"]), float(row["val_dG_std"])])
        measurements.append(dict(dataset=dataset, graph=graph, policy=policy,
                                 nodes=n, anchors=m, val_dG_mean=float(row["val_dG_mean"]),
                                 val_dG_std=float(row["val_dG_std"]),
                                 parameters=int(row["parameters"]), seeds=3))
    # The existing study uses the condition's all-rule geometric mean as reference.
    reference = {condition: math.exp(np.mean([
        math.log(r["val_dG_mean"]) for r in measurements
        if (r["dataset"], r["graph"]) == condition])) for condition in conditions}
    points = []
    ranking = {r["policy"]: r for r in read_json(GEOMETRY / "selection.json")["ranking"]}
    for policy in POLICIES:
        batch = [r for r in measurements if r["policy"] == policy]
        assert len(batch) == 20
        normalized = math.exp(np.mean([math.log(r["val_dG_mean"] / reference[r["dataset"], r["graph"]]) for r in batch]))
        mean_anchors = float(np.mean([r["anchors"] for r in batch]))
        close(normalized, ranking[policy]["relative_validation_geomean"])
        close(mean_anchors, ranking[policy]["mean_anchors"])
        points.append(dict(policy=policy, formula=LABELS[policy], mean_anchors=mean_anchors,
                           anchors_min=min(r["anchors"] for r in batch),
                           anchors_max=max(r["anchors"] for r in batch),
                           normalized_validation_dG=normalized, mean_parameters=float(np.mean([
                               r["parameters"] for r in batch])), conditions=20, seeds=3, fits=60))
    return points, measurements


def audit_downstream():
    config = read_json(DOWNSTREAM / "config.json")
    status = read_json(DOWNSTREAM / "status.json")
    previous_audit = read_json(DOWNSTREAM / "fresh_audit.json")
    assert status["status"] == "complete" and status["fresh_fits"] == 156
    assert previous_audit["passed"] and previous_audit["checked_fits"] == 156
    assert config["smoke"] is False and config["seeds"] == [0, 1, 2]
    assert set(config["policies"]) == set(POLICIES)
    metric_rows = [r for r in read_csv(DOWNSTREAM / "all_metrics.csv")
                   if r["protocol"] == "tuned" and r["method"].startswith("geoand_")]
    assert len(metric_rows) == 156
    csv_values = {(r["dataset"], int(r["seed"]), r["method"][7:]): r for r in metric_rows}
    assert len(csv_values) == 156
    points, seed_rows = [], []
    for dataset in DATASETS:
        metadata = [read_json(DOWNSTREAM / dataset / f"seed{seed}" / "dataset.json") for seed in [0, 1, 2]]
        assert metadata[0] == metadata[1] == metadata[2]
        meta = metadata[0]
        n = meta["nodes"]
        for policy in POLICIES:
            m = count_for(policy, n)
            batch = []
            for seed in [0, 1, 2]:
                path = DOWNSTREAM / dataset / f"seed{seed}" / policy / "result.json"
                result = read_json(path)
                assert result["experiment_id"] == config["experiment_id"]
                assert (result["dataset"], result["seed"], result["policy"]) == (dataset, seed, policy)
                assert result["nodes"] == n and result["landmarks"] == m
                assert not result["original_attributes_used"] and not result["reused_reference"]
                assert result["graph_sha256"] == meta["graph_sha256"]
                assert result["details"]["epochs"] == 400 and result["details"]["lr"] == .004
                np.testing.assert_array_equal(result["positions"]["landmark_nodes"],
                                              np.random.RandomState(seed).choice(n, m, replace=False))
                val = result["probes"]["tuned"]["val"]
                saved = csv_values[dataset, seed, policy]
                close([val["accuracy"], val["macro_f1"]],
                      [float(saved["val_accuracy"]), float(saved["val_macro_f1"])])
                item = dict(dataset=dataset, policy=policy, seed=seed, nodes=n, anchors=m,
                            val_accuracy_pct=100 * val["accuracy"],
                            val_macro_f1_pct=100 * val["macro_f1"],
                            parameters=result["details"]["trainable_parameters"])
                batch.append(item)
                seed_rows.append(item)
            points.append(dict(dataset=dataset, policy=policy, formula=LABELS[policy],
                               nodes=n, anchors=m, anchor_fraction=m/n,
                               val_accuracy_pct=float(np.mean([r["val_accuracy_pct"] for r in batch])),
                               val_accuracy_sd_pp=float(np.std([r["val_accuracy_pct"] for r in batch], ddof=1)),
                               val_macro_f1_pct=float(np.mean([r["val_macro_f1_pct"] for r in batch])),
                               val_macro_f1_sd_pp=float(np.std([r["val_macro_f1_pct"] for r in batch], ddof=1)),
                               parameters=batch[0]["parameters"],
                               positional_mib=4*n*m/2**20, seeds=3,
                               train_nodes=meta["split_sizes"]["train"], val_nodes=meta["split_sizes"]["val"],
                               probe="tuned", epochs=400))
    return points, seed_rows


def intersection_area(a, b):
    c = Bbox.intersection(a, b)
    return 0. if c is None else c.width * c.height


def label_layout(fig, ax, annotations, points, whiskers):
    """Separate label boxes and lengthen leaders without moving data coordinates.

    Pair costs include box overlap, leader/box intersections and leader crossings.
    Vectorized candidate costs keep multi-start layout searches inexpensive.
    """
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    dpi = fig.dpi / 72
    bounds = ax.get_window_extent(renderer).padded(-8)
    positions = np.array([ax.transData.transform((p["price"], p["score"])) for p in points])
    dimensions = []
    for label in annotations:
        label.update_positions(renderer)
        box = label.get_bbox_patch().get_window_extent(renderer)
        dimensions.append((box.width, box.height))
    mark_boxes = np.array([[x-9, y-9, x+9, y+9] for x, y in positions])
    offsets = np.array([(x, y) for y in [58, -58, 82, -82, 110, -110, 145, -145, 0]
                        for x in [0, 40, -40, 75, -75, 110, -110, 145, -145, 175, -175]
                        if x or y], dtype=float)

    def areas(a, b):
        side = np.maximum(0, np.minimum(a[:, None, 2:], b[None, :, 2:]) -
                          np.maximum(a[:, None, :2], b[None, :, :2]))
        return side[:, :, 0] * side[:, :, 1]

    def segment_hits_box(start, end, box):
        delta = end-start
        delta = np.where(np.abs(delta) < 1e-9, 1e-9, delta)
        a = (box[None, :, :2] - start[:, None, :]) / delta[:, None, :]
        b = (box[None, :, 2:] - start[:, None, :]) / delta[:, None, :]
        enter = np.maximum(np.min([a, b], axis=0).max(axis=2), 0)
        leave = np.minimum(np.max([a, b], axis=0).min(axis=2), 1)
        return leave > enter + 1e-7

    def segment_crossings(a, b):
        def cross(u, v):
            return u[..., 0]*v[..., 1] - u[..., 1]*v[..., 0]
        p, r = a["start"][:, None, :], (a["end"]-a["start"])[:, None, :]
        q, s = b["start"][None, :, :], (b["end"]-b["start"])[None, :, :]
        denominator = cross(r, s)
        safe = np.where(np.abs(denominator) < 1e-9, 1, denominator)
        t, u = cross(q-p, s)/safe, cross(q-p, r)/safe
        return (np.abs(denominator) > 1e-9) & (t > .03) & (t < .97) & (u > .03) & (u < .97)

    frontier = arena.auto_frontier(points)
    frontier_xy = np.array([ax.transData.transform((p["price"], p["score"])) for p in frontier])
    frontier_segments = dict(start=frontier_xy[:-1], end=frontier_xy[1:])
    candidates = []
    for point_index, ((px, py), (w, h)) in enumerate(zip(positions, dimensions)):
        centers = offsets*dpi + [px, py]
        boxes = np.column_stack([centers-[w/2, h/2], centers+[w/2, h/2]])
        delta = centers-[px, py]
        length = np.linalg.norm(delta, axis=1)
        unit = delta/length[:, None]
        # End at the label border, with a six-point gap at the data marker.
        half = np.array([w/2, h/2])
        distance_to_border = np.min(half/np.maximum(np.abs(unit), 1e-9), axis=1)
        visible_length = length - distance_to_border - 6*dpi
        valid = visible_length >= 44*dpi
        boxes, centers, unit, visible_length = boxes[valid], centers[valid], unit[valid], visible_length[valid]
        inside = areas(boxes, np.array([[bounds.x0, bounds.y0, bounds.x1, bounds.y1]]))[:, 0]
        outside = w*h-inside
        point_hits = areas(boxes, mark_boxes).sum(axis=1)
        whisker_hits = areas(boxes, np.array([[b.x0, b.y0, b.x1, b.y1] for b in whiskers])).sum(axis=1) if whiskers else 0
        end = centers-unit*distance_to_border[valid, None]
        start = np.broadcast_to([px, py], end.shape) + unit*6*dpi
        frontier_occlusion = segment_hits_box(frontier_segments["start"], frontier_segments["end"], boxes).sum(axis=0)
        frontier_crossings = segment_crossings(dict(start=start, end=end), frontier_segments).sum(axis=1)
        foreign_marks = np.delete(mark_boxes, point_index, axis=0)
        leader_point_hits = segment_hits_box(start, end, foreign_marks).sum(axis=1)
        local = (100*outside + 25*point_hits + .6*whisker_hits +
                 .15*np.abs(visible_length/dpi-58) + 3000*frontier_occlusion +
                 300*frontier_crossings + 3000*leader_point_hits)
        candidates.append(dict(boxes=boxes, start=start, end=end, local=local,
                               offsets=offsets[valid], leader_length=visible_length/dpi))
    pairs = {}
    for i in range(len(points)):
        for j in range(i+1, len(points)):
            a, b = candidates[i], candidates[j]
            # Pad both boxes so labels leave visible breathing room.
            expanded_a = a["boxes"] + [-8, -8, 8, 8]
            expanded_b = b["boxes"] + [-8, -8, 8, 8]
            cost = 60*areas(expanded_a, expanded_b)
            cost += 3000*segment_hits_box(a["start"], a["end"], expanded_b)
            cost += 3000*segment_hits_box(b["start"], b["end"], expanded_a).T
            cost += 350*segment_crossings(a, b)
            pairs[i, j], pairs[j, i] = cost, cost.T
    best = None
    for trial in range(40):
        order = np.random.default_rng(trial).permutation(len(points))
        chosen = {}
        for i in order:
            scores = candidates[i]["local"].copy()
            for j, k in chosen.items():
                scores += pairs[i, j][:, k]
            chosen[i] = int(np.argmin(scores))
        for _ in range(10):
            changed = False
            for i in order:
                scores = candidates[i]["local"].copy()
                for j, k in chosen.items():
                    if i != j:
                        scores += pairs[i, j][:, k]
                selection = int(np.argmin(scores))
                changed |= chosen[i] != selection
                chosen[i] = selection
            if not changed:
                break
        total = sum(candidates[i]["local"][chosen[i]] for i in range(len(points)))
        total += sum(pairs[i, j][chosen[i], chosen[j]] for i in range(len(points)) for j in range(i+1, len(points)))
        if best is None or total < best[0]:
            best = total, chosen
    _, chosen = best
    layout = {}
    for i, label in enumerate(annotations):
        dx, dy = candidates[i]["offsets"][chosen[i]]
        label.set_position((dx, dy))
        label.set_ha("center")
        label.set_va("center")
        layout[points[i]["name"]] = dict(dx=float(dx), dy=float(dy),
            visible_leader_points=float(candidates[i]["leader_length"][chosen[i]]))
    fig.canvas.draw()
    actual = [label.get_bbox_patch().get_window_extent(fig.canvas.get_renderer()).padded(2)
              for label in annotations]
    overlap_pairs = [[points[i]["name"], points[j]["name"]] for i in range(len(actual))
                     for j in range(i+1, len(actual)) if intersection_area(actual[i], actual[j]) > 1]
    assert not overlap_pairs, overlap_pairs
    return layout


def chart(name, rows, geometry, out, logical_rule_count=None, geometry_metric="normalized_validation_dG", geometry_xscale="log"):
    assert len(rows) == len(POLICIES) and {r["policy"] for r in rows} == set(POLICIES)
    rule_count = len(rows) if logical_rule_count is None else logical_rule_count
    seed_counts = {r["seeds"] for r in rows}
    assert len(seed_counts) == 1
    seed_count = seed_counts.pop()
    rows = sorted(rows, key=lambda r: POLICIES.index(r["policy"]))
    points = []
    for row in rows:
        p = row["policy"]
        points.append(dict(name=p, price=row["mean_anchors"] if geometry else row["anchors"],
                           score=-row[geometry_metric] if geometry else row["val_accuracy_pct"],
                           color=COLORS[p], featured=False, frontier=False, show_label=True,
                           label_text=FORMULAS[p], dx=0, dy=35, label_size=14 if rule_count<=13 else 13, **row))
    xmin, xmax = min(p["price"] for p in points), max(p["price"] for p in points)
    low = min(p["score"] - (0 if geometry else p["val_accuracy_sd_pp"]) for p in points)
    high = max(p["score"] + (0 if geometry else p["val_accuracy_sd_pp"]) for p in points)
    raw_geometry = geometry and geometry_metric == "raw_validation_dG_geomean"
    padding = max((high-low)*.22, 1e-12 if raw_geometry else .1)
    ylim = [low-padding, high+padding]
    ylocator = MaxNLocator(nbins=7)
    yticks = [float(t) for t in ylocator.tick_values(*ylim) if ylim[0] <= t <= ylim[1]]
    raw_ticks = [50, 100, 200, 300, 500, 700, 1000, 1500, 2000, 3000,
                 5000, 7000, 10000, 15000, 20000, 30000, 50000]
    ticks = []
    for t in raw_ticks:
        if xmin/1.4 < t < xmax*1.4 and (not ticks or t/ticks[-1] >= 1.55):
            ticks.append(t)
    linear_geometry = geometry and geometry_xscale == "linear"
    assert geometry_xscale in ("linear", "log")
    if linear_geometry:
        ticks = list(range(0, int(np.ceil(xmax/1000))*1000+1, 1000))
    config = json.loads((SKILL / "assets/style.json").read_text())
    config.update(frontier_extend_to_edges=False, detail_callouts=[])
    config["figure"] = dict(size_inches=[14, 9.5] if rule_count<=13 else [17, 11.5], axes_rect=[.11, .125, .82, .695],
                            tick_fontsize=12, axis_label_fontsize=14)
    config["theme"].update(background=BG, ink=INK, frontier=FRONTIER)
    config["axes"] = dict(xlabel=("Mean actual anchors (linear scale)" if linear_geometry else
                                  "Mean actual anchors (log scale)") if geometry else
                          "Actual anchors (log scale)",
                          ylabel=(r"Validation $d_G$ ($\times 10^{-3}$; lower is better)" if raw_geometry else
                                  r"Normalized validation $d_G$ (lower is better)") if geometry else
                          "Validation accuracy (%)", xlim=[xmin/1.45, xmax*1.45],
                          ylim=ylim, xticks=ticks, yticks=yticks)
    config["typography"] = dict(text_family="Helvetica Neue", text_style="Regular",
                                text_font_file=str(TEXT_FONT), title_color="#000000",
                                title_weight="normal", math_fontset="cm")
    # Reuse the canonical Arena implementation for the plot, labels and frontier.
    fig = arena.draw_chart(points, config, "auto")
    ax = fig.axes[0]
    if linear_geometry:
        ax.set_xscale("linear")
        ax.set_xlim(0, ticks[-1]*1.04)
        ax.set_xticks(ticks)
        config["axes"].update(xscale="linear", xlim=[0, ticks[-1]*1.04])
    ax.xaxis.set_major_formatter(FixedFormatter([f"{t:,}" for t in ticks]))
    if geometry:
        # Negation is only an orientation adapter for the higher-is-better renderer.
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, pos: f"{-v * (1000 if raw_geometry else 1):g}"))
    ax.tick_params(pad=10)
    for i, collection in enumerate(ax.collections[:len(points)]):
        collection.set_sizes([62])
        if points[i]["policy"].startswith("power"):
            collection.set_facecolor(BG)
            collection.set_edgecolor(COLORS[points[i]["policy"]])
            collection.set_linewidth(1.7)
            collection.set_sizes([88])
            collection.set_zorder(5)
    whiskers = []
    if not geometry:
        for p in points:
            ax.errorbar(p["price"], p["score"], yerr=p["val_accuracy_sd_pp"], fmt="none",
                        ecolor=p["color"], elinewidth=.9, alpha=.3, capsize=3, zorder=1)
            a, b = ax.transData.transform((p["price"], p["score"]-p["val_accuracy_sd_pp"])), ax.transData.transform(
                (p["price"], p["score"]+p["val_accuracy_sd_pp"]))
            whiskers.append(Bbox.from_extents(a[0]-2, a[1], b[0]+2, b[1]))
    title = f"Geometry recovery | {rule_count} anchor rules" if geometry else f"{name} | {rule_count} anchor rules"
    if rule_count!=len(rows):title+=f" | {len(rows)} unique budgets"
    subtitle = (f"10 datasets × 2 graph constructions | {seed_count} seeds | "
                + ("geometric mean of raw validation error" if raw_geometry else "100 epochs")) if geometry else (
        rf"$N = {rows[0]['nodes']:,}$ (largest connected component) | {seed_count} seeds, mean ± SD | 400 epochs")
    title_artist = fig.text(.11, .95, title, fontsize=22, weight="normal", color="#000000")
    fig.text(.11, .90, subtitle, fontsize=12, color="#6b655f")
    handles = [Line2D([], [], color=FRONTIER, lw=2.3, label="Validation Pareto frontier"),
               Line2D([], [], color="#655f59", marker="s", linestyle="none", markersize=6,
                      label="Square-root rule"),
               Line2D([], [], color="#655f59", marker="s", markerfacecolor=BG, linestyle="none",
                      markersize=7, label="Power rule")]
    ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(0, 1.025), ncol=3,
              frameon=False, fontsize=10, borderaxespad=0, handlelength=2)
    annotations = [a for a in ax.texts if isinstance(a, Annotation)]
    assert len(annotations) == len(rows)
    for annotation in annotations:
        annotation.arrow_patch.set_linewidth(.9)
        annotation.arrow_patch.set_alpha(.72)
        annotation.arrow_patch.shrinkB = 6
    for text in fig.findobj(Text):
        text.set_fontfamily("Helvetica Neue")
        text.set_fontweight("normal")
        text.set_fontstyle("normal")
    layout = label_layout(fig, ax, annotations, points, whiskers)
    for p in points:
        p.update(layout[p["name"]])
    # Independent dominance test guards axis/metric orientation in the adapter.
    independent = {p["name"] for p in points if not any(
        q["price"] <= p["price"] and q["score"] >= p["score"] and (
            q["price"] < p["price"] or q["score"] > p["score"]) for q in points)}
    computed = {p["name"] for p in arena.auto_frontier(points)}
    assert independent == computed
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    clipped = []
    for text in fig.findobj(Text):
        if text.get_visible() and text.get_text():
            box = text.get_window_extent(renderer)
            if box.x0 < 0 or box.y0 < 0 or box.x1 > fig.bbox.width or box.y1 > fig.bbox.height:
                clipped.append(text.get_text())
    assert not clipped, clipped
    assert ax.get_xlim()[0] < ax.get_xlim()[1]
    assert title_artist.get_color() == "#000000" and title_artist.get_fontweight() == "normal"
    assert plt.rcParams["mathtext.fontset"] == "cm"
    assert len(fig.texts) == 2
    font_paths = {str(Path(font_manager.findfont(text.get_fontproperties())).resolve())
                  for text in fig.findobj(Text) if text.get_visible() and text.get_text()}
    assert font_paths == {str(TEXT_FONT.resolve())}, font_paths
    prefix = "geometry_arena" if geometry else f"{name}_arena"
    # CSV is directly accepted by the skill renderer; context columns are retained.
    write_csv(out / f"{prefix}_points.csv", points)
    (out / f"{prefix}_style.json").write_text(json.dumps(config, indent=2) + "\n")
    for extension in ["png", "pdf", "svg"]:
        fig.savefig(out / f"{prefix}.{extension}", dpi=180, facecolor=BG)
    qa = dict(chart=prefix, points=len(rows), labels=len(rows), logical_rules=rule_count, seeds=seed_count, label_overlap_pairs=[], clipped_text=[],
              increasing_log_x=not linear_geometry, increasing_linear_x=linear_geometry,
              dollar_ticks_removed=True, no_footer=True,
              text_font="Helvetica Neue Regular", text_font_file=str(TEXT_FONT),
              title_color="#000000", title_weight="normal", math_font="Computer Modern",
              minimum_visible_leader_points=min(p["visible_leader_points"] for p in points),
              actual_coordinates_jittered=False, frontier_policies=sorted(computed),
              geometry_metric=geometry_metric if geometry else None,
              geometry_internal_score=("negative raw dG; positive scientific tick labels" if raw_geometry else
                                       "negative normalized dG; positive tick labels") if geometry else None)
    return fig, qa


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    font_manager.fontManager.addfont(str(TEXT_FONT))
    plt.rcParams.update({"font.family": "Helvetica Neue", "font.size": 12,
                         "font.weight": "normal", "font.style": "normal",
                         "axes.titleweight": "normal", "mathtext.fontset": "cm",
                         "pdf.fonttype": 42, "svg.fonttype": "path"})
    geometry, conditions = audit_geometry()
    downstream, seeds = audit_downstream()
    write_csv(out / "geometry_conditions.csv", conditions)
    write_csv(out / "geometry_points.csv", geometry)
    write_csv(out / "downstream_points.csv", downstream)
    write_csv(out / "downstream_validation_seeds.csv", seeds)
    panels = []
    with PdfPages(out / "all_arena_figures.pdf") as pdf:
        for name, rows, is_geometry in [("geometry", geometry, True)] + [
                (d, [r for r in downstream if r["dataset"] == d], False) for d in DATASETS]:
            fig, qa = chart(name, rows, is_geometry, out)
            pdf.savefig(fig, facecolor=BG)
            plt.close(fig)
            panels.append(qa)
            print(json.dumps(qa), flush=True)
    # A contact sheet is only an index; all four full-size figures remain separate.
    canvas = Image.new("RGB", (2240, 1520), BG)
    for i, dataset in enumerate(DATASETS):
        with Image.open(out / f"{dataset}_arena.png") as image:
            image = image.convert("RGB")
            image.thumbnail((1120, 760), Image.Resampling.LANCZOS)
            canvas.paste(image, ((i % 2)*1120, (i // 2)*760))
    canvas.save(out / "downstream_preview.png")
    SOURCES.update([Path(__file__).resolve(), SKILL / "SKILL.md", SKILL / "scripts/render.py",
                    SKILL / "assets/style.json", PROJECT / "task/downstream_task/anchor_ratio/budget_rules.py",
                    TEXT_FONT])
    (out / "provenance.json").write_text(json.dumps({str(p): sha(p) for p in sorted(SOURCES)}, indent=2) + "\n")
    (out / "rule_colors.json").write_text(json.dumps(COLORS, indent=2) + "\n")
    (out / "qa.json").write_text(json.dumps(dict(
        geometry_fits_checked=780, downstream_fits_checked=156,
        validation_only_pareto=True, original_coordinates_preserved=True,
        original_probe_and_geometry_replay_audits_passed=True,
        standalone_charts=5, combined_pdf_pages=5, panels=panels,
        visual_inspection="pending"), indent=2) + "\n")
    notes = ["# 13 种锚点规则：Arena 风格可视化", "",
             "5 张独立图：geometry_arena 和 Cora/CiteSeer/PubMed/Photo_arena；每张均导出 PNG、SVG、PDF。",
             "all_arena_figures.pdf 汇总五页；downstream_preview.png 仅作四图预览，不合并计算指标。", "",
             "直接复用已安装 arena-chart 的 draw_chart 和 auto_frontier；暖白底、从左到右递增的对数预算轴、",
             "方形点、彩色标签框、引线和亮绿色自动 Pareto 前沿。所有规则同等标注，颜色跨图一致；",
             "实心方块表示平方根系数规则，空心方块表示幂律规则，以保留近重合点的可辨认性。", "",
             "横轴是实际锚点数，不是美元或实测运行时间；越靠右预算越大。",
             "普通文字统一 Helvetica Neue Regular；标题纯黑 Regular；数学变量采用 Computer Modern。",
             "移除图底部小字；标签引线最短 44 pt，加大框间距并惩罚引线交叉；点坐标没有移动。",
             "几何图纵轴是归一化验证 dG（越高位置误差越低），下游为验证 Accuracy（越高越好）。",
             "点坐标从未抖动，前沿仅连接已测均值，不延伸到未测区间，不代表统计显著性或唯一拐点。", "",
             "几何恢复：780 次正式训练，10 个可用数据集 × 2 种构图 × 3 seed × 13 规则。",
             "8 个数据集 N=5000，grid N=4900，Adult N=2490；clusters 两图不连通，不纳入汇总。",
             "先各条件取三个 seed 的 dG 均值，再除以该条件 13 规则的几何均值，最后对 20 条件等权几何平均。",
             "横轴为同样 20 条件的平均实际锚点数，最小/最大数量见 geometry_points.csv。",
             "内部 score=-dG 仅适配原渲染器最大化 score 的 Pareto 算法，纵轴刻度恢复正 dG；没有创建新的质量分数。", "",
             "下游：156 次正式训练，四数据集分别呈现，实际最大连通分量 N=2485/2120/19717/7487。",
             "采用原 tuned 探针；C 按验证 Accuracy 选择。点为 seed 0/1/2 均值，误差棒为样本标准差，非置信区间。",
             "各图坐标范围按数据独立设定。所有规则向上取整并截断到 N。",
             "图中不使用测试指标，不混入历史 8 规则/固定数量/smoke 结果，也不混入其他模型基线。", "",
             "核验：780 几何逐次结果和 156 下游逐次结果的正式实验标识、锚点公式/随机索引、",
             "图/划分身份、轮数及验证指标汇总；几何均值/标准差对照原 summary，归一化排名对照 selection。",
             "使用既有 fresh_audit 中重放预测/探针的通过记录；本次不重训、不修改原始实验输出。",
             "附带逐条件/逐 seed 数据、自动前沿、标签布局配置和来源 SHA256。", "",
             "复现：", "```bash",
             f"/home/lirq/yanglei/.codex/skill-runtimes/arena-chart/bin/python {Path(__file__).resolve()}",
             "```", "",
             "每张 _points.csv 兼容 arena-chart 数据约定，_style.json 是所用样式。精确复现还需要本脚本的",
             "锚点轴刻度、几何 dG 方向、下游误差棒和版面标题等适配。仅直接调用通用 CLI 不会包含这些适配。", ""]
    (out / "README.md").write_text("\n".join(notes))
    print(f"Output: {out}")


if __name__ == "__main__":
    main()
