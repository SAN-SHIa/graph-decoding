"""Redraw all thirteen rules with five seeds and the approved Arena typography.

Use /home/lirq/yanglei/.codex/skill-runtimes/arena-chart/bin/python.
All means and sample SD are recomputed from audited per-seed validation results.
"""
import argparse
import csv
import hashlib
import importlib.util
import json
import logging
import math
from pathlib import Path
import subprocess
import zipfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
from PIL import Image


PROJECT = Path(__file__).resolve().parents[2]
STYLE_SCRIPT = PROJECT / "reproduction/anchor_arena13_20261019/render.py"
spec = importlib.util.spec_from_file_location("arena13_style", STYLE_SCRIPT)
style = importlib.util.module_from_spec(spec)
spec.loader.exec_module(style)

GEOMETRY = PROJECT / "task/geoand/outputs/anchor_seed5_geometry_20261019"
DOWNSTREAM = PROJECT / "task/downstream_task/outputs/anchor_seed5_downstream_20261019"
ANALYSIS = PROJECT / "task/geoand/outputs/anchor_seed5_comparison_20261019"
OUT = PROJECT / "task/geoand/outputs/anchor_seed5_arena_helvetica_20261019"
ALL_SEEDS = [0, 1, 2, 3, 4]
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


def audited_records(folder, expected, geometry):
    config, status = read_json(folder/"config.json"), read_json(folder/"status.json")
    assert status["status"] == "complete" and status["total_fits"] == expected
    assert status["seeds"] == config["all_seeds"] == ALL_SEEDS
    assert set(config["policies"]) == set(style.POLICIES) and not config["smoke"]
    audit = read_json(folder/"fresh_and_reference_audit.json")
    assert audit["passed"] and audit["checked_results"] == expected
    assert len(audit["results"]) == expected and all(r["passed"] for r in audit["results"])
    replay_key = "replayed_train_val_dG" if geometry else "full_probe_replay"
    assert all(r[replay_key] for r in audit["results"])
    provenance = read_json(folder/"result_provenance.json")
    assert len(provenance) == expected
    results, keys = [], set()
    for source in provenance:
        path = Path(source["path"])
        assert sha(path) == source["sha256"], path
        result = read_json(path)
        reused = result["seed"] in [0, 1, 2]
        assert source["reused"] == reused
        assert result["experiment_id"] == (config["reference_experiment_id"] if reused else config["experiment_id"])
        assert result["seed"] in ALL_SEEDS and result["policy"] in style.POLICIES
        m = result["anchors"] if geometry else result["landmarks"]
        assert m == style.count_for(result["policy"], result["nodes"])
        expected_path = Path(config["reference"] if reused else config["output"])/result["dataset"]/f"seed{result['seed']}"
        if geometry:
            expected_path /= result["graph"]
        assert path == expected_path/result["policy"]/"result.json"
        anchors = result["anchor_nodes"] if geometry else result["positions"]["landmark_nodes"]
        np.testing.assert_array_equal(anchors, np.random.RandomState(result["seed"]).choice(result["nodes"], m, replace=False))
        key = (result["dataset"], result.get("graph"), result["policy"], result["seed"])
        assert key not in keys
        keys.add(key)
        results.append(dict(result, source_result=str(path), reused_in_combined_batch=reused))
    assert sum(r["reused_in_combined_batch"] for r in results) == status["reused_fits"]
    assert expected-status["reused_fits"] == status["fresh_fits"]
    return results


def geometry_data():
    runs = audited_records(GEOMETRY, 1300, True)
    # The combined file must describe exactly these source results, once each.
    combined = read_json(GEOMETRY/"all_runs.json")
    assert len(combined) == 1300
    lookup = {(r["dataset"], r["graph"], r["policy"], r["seed"]): r for r in combined}
    assert len(lookup) == 1300
    identities = {}
    for r in runs:
        row = lookup[r["dataset"], r["graph"], r["policy"], r["seed"]]
        assert row["source_result"] == r["source_result"] and r["epochs"] == 100
        for field in ["val_dG", "anchors", "nodes", "graph_sha256", "split_sha256", "coordinates_sha256"]:
            assert row[field] == r[field]
        key = r["dataset"], r["graph"], r["seed"]
        identity = tuple(r[f] for f in ["graph_sha256", "split_sha256", "coordinates_sha256"])
        assert identities.setdefault(key, identity) == identity
    summary = read_csv(GEOMETRY/"validation_summary.csv")
    assert len(summary) == 260
    assert len({(r["dataset"], r["graph"], r["policy"]) for r in summary}) == 260
    conditions = []
    seed_rows = []
    for row in summary:
        selected = [r for r in runs if (r["dataset"], r["graph"], r["policy"]) == (row["dataset"], row["graph"], row["policy"])]
        assert sorted(r["seed"] for r in selected) == ALL_SEEDS and int(row["n"]) == 5
        values = [r["val_dG"] for r in selected]
        style.close([np.mean(values), np.std(values, ddof=1)], [float(row["val_dG_mean"]), float(row["val_dG_std"])])
        assert all(r["anchors"] == int(row["anchors"]) and r["nodes"] == int(row["nodes"]) for r in selected)
        conditions.append(dict(dataset=row["dataset"], graph=row["graph"], policy=row["policy"],
                               nodes=int(row["nodes"]), anchors=int(row["anchors"]),
                               val_dG_mean=float(np.mean(values)), val_dG_std=float(np.std(values, ddof=1)),
                               parameters=selected[0]["parameters"], seeds=5))
        for r in selected:
            seed_rows.append({k:r[k] for k in ["dataset", "graph", "policy", "seed", "nodes", "anchors", "val_dG", "source_result", "reused_in_combined_batch"]})
    keys = sorted({(r["dataset"], r["graph"]) for r in conditions})
    assert len(keys) == 20
    assert set(d for d, g in keys) == set(read_json(GEOMETRY/"config.json")["datasets"])-{"clusters"}
    reference = {key: math.exp(np.mean([math.log(r["val_dG_mean"]) for r in conditions if (r["dataset"], r["graph"]) == key])) for key in keys}
    expected = {r["policy"]:r for r in read_json(GEOMETRY/"selection.json")["ranking"]}
    analysis = {r["policy"]:r for r in read_csv(ANALYSIS/"geometry_points.csv")}
    points = []
    for policy in style.POLICIES:
        rows = [r for r in conditions if r["policy"] == policy]
        assert len(rows) == 20
        error = math.exp(np.mean([math.log(r["val_dG_mean"]/reference[r["dataset"], r["graph"]]) for r in rows]))
        anchors = float(np.mean([r["anchors"] for r in rows]))
        style.close(error, expected[policy]["relative_validation_geomean"])
        style.close(error, float(analysis[policy]["relative_validation_dG"]))
        points.append(dict(policy=policy, formula=style.LABELS[policy], mean_anchors=anchors,
                           anchors_min=min(r["anchors"] for r in rows), anchors_max=max(r["anchors"] for r in rows),
                           normalized_validation_dG=error, mean_parameters=float(np.mean([r["parameters"] for r in rows])),
                           conditions=20, seeds=5, fits=100))
    return points, conditions, seed_rows


def downstream_data():
    records = audited_records(DOWNSTREAM, 260, False)
    metrics = [r for r in read_csv(DOWNSTREAM/"all_metrics.csv") if r["protocol"] == "tuned"]
    assert len(metrics) == 260
    lookup = {(r["dataset"], r["policy"], int(r["seed"])):r for r in metrics}
    assert len(lookup) == 260
    summary = [r for r in read_csv(DOWNSTREAM/"summary.csv") if r["protocol"] == "tuned"]
    summaries = {(r["dataset"], r["policy"]):r for r in summary}
    assert len(summaries) == len(summary) == 52
    analysis = {(r["dataset"], r["policy"]):r for r in read_csv(ANALYSIS/"downstream_dataset_points.csv")}
    points, seed_rows = [], []
    for dataset in style.DATASETS:
        # The fixed label split is unchanged across all five downstream seeds.
        old_reference = Path(read_json(DOWNSTREAM/"config.json")["reference"])
        metadata = read_json(old_reference/dataset/"seed0/dataset.json")
        n = metadata["nodes"]
        for policy in style.POLICIES:
            group = [r for r in records if r["dataset"] == dataset and r["policy"] == policy]
            assert sorted(r["seed"] for r in group) == ALL_SEEDS
            m = style.count_for(policy, n)
            group_values = []
            for r in group:
                assert r["nodes"] == n and r["landmarks"] == m
                assert r["graph_sha256"] == metadata["graph_sha256"] and not r["original_attributes_used"]
                assert r["details"]["epochs"] == 400 and r["details"]["lr"] == .004
                val = r["probes"]["tuned"]["val"]
                saved = lookup[dataset, policy, r["seed"]]
                assert saved["source_result"] == r["source_result"]
                style.close([val["accuracy"], val["macro_f1"]], [float(saved["val_accuracy"]), float(saved["val_macro_f1"])])
                item = dict(dataset=dataset, policy=policy, seed=r["seed"], nodes=n, anchors=m,
                            val_accuracy_pct=100*val["accuracy"], val_macro_f1_pct=100*val["macro_f1"],
                            parameters=r["details"]["trainable_parameters"], source_result=r["source_result"],
                            reused_in_combined_batch=r["reused_in_combined_batch"])
                seed_rows.append(item)
                group_values.append(item)
            saved_summary = summaries[dataset, policy]
            assert int(saved_summary["n"]) == 5 and int(saved_summary["anchors"]) == m
            item = dict(dataset=dataset, policy=policy, formula=style.LABELS[policy], nodes=n, anchors=m,
                        anchor_fraction=m/n, parameters=group_values[0]["parameters"],
                        positional_mib=4*n*m/2**20, seeds=5, train_nodes=metadata["split_sizes"]["train"],
                        val_nodes=metadata["split_sizes"]["val"], probe="tuned", epochs=400)
            for metric in ["val_accuracy", "val_macro_f1"]:
                values = [r[metric+"_pct"] for r in group_values]
                mean, sd = float(np.mean(values)), float(np.std(values, ddof=1))
                style.close([mean, sd], [100*float(saved_summary[metric+"_mean"]), 100*float(saved_summary[metric+"_std"])])
                style.close([mean, sd], [float(analysis[dataset, policy][metric+"_pct"]), float(analysis[dataset, policy][metric+"_sd_pp"])])
                item[metric+"_pct"], item[metric+"_sd_pp"] = mean, sd
            points.append(item)
    return points, seed_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    analysis = read_json(ANALYSIS/"analysis.json")
    assert analysis["status"] == "complete" and analysis["seeds"] == ALL_SEEDS
    geometry, conditions, geometry_seeds = geometry_data()
    downstream, downstream_seeds = downstream_data()
    for name, rows in [("geometry_points", geometry), ("geometry_conditions", conditions),
                       ("geometry_validation_seeds", geometry_seeds), ("downstream_points", downstream),
                       ("downstream_validation_seeds", downstream_seeds)]:
        style.write_csv(out/f"{name}.csv", rows)
    font_manager.fontManager.addfont(str(style.TEXT_FONT))
    plt.rcParams.update({"font.family":"Helvetica Neue", "font.size":12, "font.weight":"normal",
                         "font.style":"normal", "axes.titleweight":"normal", "mathtext.fontset":"cm",
                         "pdf.fonttype":42, "svg.fonttype":"path"})
    # The installed font has historic timestamp fields; they do not affect glyphs.
    logging.getLogger("fontTools.ttLib.tables._h_e_a_d").setLevel(logging.ERROR)
    panels = []
    with PdfPages(out/"all_arena_figures.pdf") as pdf:
        for name, rows, is_geometry in [("geometry", geometry, True)] + [
                (d, [r for r in downstream if r["dataset"] == d], False) for d in style.DATASETS]:
            fig, qa = style.chart(name, rows, is_geometry, out)
            assert qa["seeds"] == 5
            pdf.savefig(fig, facecolor=style.BG)
            plt.close(fig)
            panels.append(qa)
            print(json.dumps(qa), flush=True)
    preview = Image.new("RGB", (2240, 1520), style.BG)
    for index, dataset in enumerate(style.DATASETS):
        with Image.open(out/f"{dataset}_arena.png") as source:
            image = source.convert("RGB")
            image.thumbnail((1120, 760), Image.Resampling.LANCZOS)
            preview.paste(image, ((index%2)*1120, (index//2)*760))
    preview.save(out/"downstream_preview.png")
    fonts = subprocess.check_output(["pdffonts", str(out/"all_arena_figures.pdf")], text=True)
    assert all(font in fonts for font in ["HelveticaNeue", "Cmmi10", "Cmr10", "Cmex10", "Cmsy10"])
    (out/"embedded_fonts.txt").write_text(fonts)
    SOURCES.update([Path(__file__).resolve(), STYLE_SCRIPT, style.SKILL/"SKILL.md", style.SKILL/"scripts/render.py",
                    style.SKILL/"assets/style.json", style.TEXT_FONT, PROJECT/"task/downstream_task/anchor_ratio/budget_rules.py"])
    (out/"provenance.json").write_text(json.dumps({str(p):sha(p) for p in sorted(SOURCES)}, indent=2)+"\n")
    qa = dict(seeds=ALL_SEEDS, geometry_results_checked=1300, downstream_results_checked=260,
              source_result_hashes_verified=True, exact_five_seeds_per_condition=True,
              validation_means_and_sample_sd_recomputed=True, uses_test_for_pareto=False,
              embedded_fonts_verified=True, panels=panels, visual_inspection="pending")
    (out/"qa.json").write_text(json.dumps(qa, indent=2)+"\n")
    notes = ["# 五 seed：13 条锚点规则的 Arena 图", "",
             "5 张独立图：几何恢复汇总，以及 Cora/CiteSeer/PubMed/Photo 各一张。PNG/SVG/PDF 均已导出。",
             "使用 seed 0、1、2、3、4，原 0–2 经核验复用，新增 3–4；不是把原三个 seed 与五 seed 汇总重复合并。",
             "几何恢复共 1300 条结果，下游共 260 条；已验证逐次结果 SHA256、身份和各条件恰好五个 seed。", "",
             "沿用用户确认样式：横轴从左到右递增的对数刻度，Helvetica Neue Regular 普通文字，",
             "纯黑 Regular 标题，Computer Modern 数学变量，加长标签引线，无底部小字。",
             "使用已安装 arena-chart 原生绘图和自动 Pareto 算法；仅标签移动，数据点没有抖动。", "",
             "几何图：每个数据集/构图条件先对五 seed 的验证 dG 取算术均值，再除以同条件十三规则",
             "的几何均值，最后对二十个条件等权几何平均。纵轴越靠上误差越低，横轴为平均实际锚点数。",
             "八个数据集 5000 节点，Grid 4900，Adult 2490；Clusters 两图不连通，维持原排除记录。",
             "几何聚合不添加未经定义的 seed 误差棒。", "",
             "下游图：各自最大连通分量 N=2485/2120/19717/7487，原 tuned 线性探针。",
             "点为五 seed 验证 Accuracy 均值，误差棒为样本标准差（ddof=1），不是置信区间。",
             "所有十三条规则同等呈现，绿色前沿仅用五 seed 验证均值重新计算；测试指标不参与。", "",
             "源数据与既有五 seed summary/selection/analysis 逐项核对。来源清单和自动版面检查见 provenance.json/qa.json。",
             "本次只重新汇总和绘图，不重训。现有审计中的预测/探针重放通过记录保留并核验。", "",
             "下载文件：all_arena_figures.pdf 五页汇总；downstream_preview.png 四张独立下游图的预览；",
             "*_points.csv 与 *_style.json 为绘图数据和样式，逐 seed 数据可复核均值及样本标准差。", "",
             "复现：", "```bash",
             f"/home/lirq/yanglei/.codex/skill-runtimes/arena-chart/bin/python {Path(__file__).resolve()}",
             "```", ""]
    (out/"README.md").write_text("\n".join(notes))
    bundle = out/"arena_13_rules_5seeds.zip"
    with zipfile.ZipFile(bundle, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(out.iterdir()):
            if path.is_file() and path != bundle:
                archive.write(path, arcname="arena_13_rules_5seeds/"+path.name)
    print(f"Output: {out}")


if __name__ == "__main__":
    main()
