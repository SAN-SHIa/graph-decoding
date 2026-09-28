"""Report every predeclared BC checkpoint; recommend by validation only."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from report import plot_summary


def generate_report(output):
    output = Path(output)
    config = json.loads((output / "config.json").read_text())
    results = [json.loads(p.read_text()) for p in sorted(output.glob("*/seed*/*.json"))]
    results = [r for r in results if "probes" in r]
    expected = len(config["datasets"]) * len(config["seeds"]) * len(config["methods"])
    last = max(config["checkpoints"])
    rows = []
    for ds in config["datasets"]:
        for method in config["methods"]:
            subset = [r for r in results if r["dataset"] == ds and r["method"] == method]
            if not subset:
                continue
            for probe in ("author", "tuned"):
                row = {"dataset": ds, "method": method, "probe": probe, "runs": len(subset),
                       "seeds": ",".join(str(r["seed"]) for r in subset), "dimension": subset[0]["dimension"],
                       "parameters": subset[0]["details"]["trainable_parameters"],
                       "representation_seconds_mean": float(np.mean([r["representation_seconds"] for r in subset])),
                       "lr_nonconverged_runs": sum(not r["probes"][probe]["converged"] for r in subset)}
                for part in ("val", "test"):
                    for metric in ("accuracy", "macro_f1"):
                        a = np.array([r["probes"][probe][part][metric] for r in subset])
                        prefix = metric if part == "test" else f"val_{metric}"
                        row[prefix + "_mean"] = float(a.mean())
                        row[prefix + "_std"] = float(a.std(ddof=1)) if len(a) > 1 else 0.0
                rows.append(row)
    if rows:
        with (output / "summary.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    lines = ["# B+C 第二轮优化结果", "", f"完成 {len(results)}/{expected} 个固定检查点结果。", "",
             "- 主指标：训练节点拟合标准化、验证集选LR的C、测试Accuracy；同时完整报告Macro-F1与作者原始LR。",
             f"- 固定种子{config['seeds']}，split{config['split_seed']}，输出{config['dim']}维；检查点{config['checkpoints']}。",
             f"- 主比较：优化方法{last}轮 vs 原BC同轮数；100/200是同一训练轨迹，不能算作独立重复。",
             "- 全图可见、无节点属性、编码器无类别监督；500地标来自图距离。D未运行。",
             "- 边/游走对数相同；重构/VC有额外计算和参数，不声称计算量严格相同。",
             "- 位置预处理成本计入每个方法；多GPU共享负载，计时不构成严格速度比较。",
             "- 本轮数据集已在第一轮开发中使用；结果不是新的独立泛化证明。",
             "- 详细设置、引用与预设比较见BC_OPTIMIZATION_PLAN.md。", ""]
    for probe, title in (("tuned", "主指标：标准化、验证集选C的LR"), ("author", "作者原始LR：不标准化，C=1")):
        lines += [f"## {title}", "", "百分数：均值 ± 样本标准差；保留所有固定检查点。", "",
                  "| 数据集 | 方法 | 次数 | 测试Accuracy | 测试Macro-F1 | 验证Accuracy均值 | 参数量 | 表示秒 |",
                  "|---|---|---:|---:|---:|---:|---:|---:|"]
        for row in rows:
            if row["probe"] == probe:
                lines.append(f"| {row['dataset']} | {row['method']} | {row['runs']} | "
                             f"{100*row['accuracy_mean']:.2f} ± {100*row['accuracy_std']:.2f} | "
                             f"{100*row['macro_f1_mean']:.2f} ± {100*row['macro_f1_std']:.2f} | "
                             f"{100*row['val_accuracy_mean']:.2f} | {row['parameters']} | "
                             f"{row['representation_seconds_mean']:.1f} |")
        lines.append("")
    by_key = {(r["dataset"], r["method"], r["seed"]): r for r in results}
    pairs = [(f"{v}_e{last}", f"bc_e{last}") for v in config["variants"] if v != "bc"]
    pairs += [(f"{v}_e{last}", "icml2023") for v in config["variants"]]
    if len(config["checkpoints"]) > 1:
        pairs += [(f"{v}_e{last}", f"{v}_e{min(config['checkpoints'])}") for v in config["variants"]]
    pairs += [(f"bc_skip_reconstruct_e{last}", f"{v}_e{last}") for v in
              ("bc_skip", "bc_reconstruct", "control_skip_reconstruct")]
    pairs += [(f"bc_reconstruct_e{last}", f"control_mlp_reconstruct_e{last}")]
    lines += ["## 主指标逐种子配对差值", "", "单位为百分点；括号内为严格大于0的种子数。", ""]
    for ds in config["datasets"]:
        lines += [f"### {ds}", ""]
        for left, right in pairs:
            delta = [100 * (by_key[ds, left, s]["probes"]["tuned"]["test"]["accuracy"]
                            - by_key[ds, right, s]["probes"]["tuned"]["test"]["accuracy"])
                     for s in config["seeds"] if (ds, left, s) in by_key and (ds, right, s) in by_key]
            if delta:
                std = np.std(delta, ddof=1) if len(delta) > 1 else 0.0
                lines.append(f"- {left} − {right}: {np.mean(delta):+.2f} ± {std:.2f}; "
                             f"({sum(d > 0 for d in delta)}/{len(delta)}); "
                             f"逐种子 {[round(d, 3) for d in delta]}")
        lines.append("")
    if len(results) == expected:
        candidates = []
        for v in config["variants"]:
            if not v.startswith("bc"):
                continue
            method = f"{v}_e{last}"
            values = [by_key[ds, method, s]["probes"]["tuned"]["val"]["accuracy"]
                      for ds in config["datasets"] for s in config["seeds"]]
            candidates.append({"method": method, "validation_accuracy_mean": float(np.mean(values))})
        candidates.sort(key=lambda x: -x["validation_accuracy_mean"])
        if candidates:
            selection = {"criterion": "equal_dataset_mean_final_epoch_validation_accuracy",
                         "candidates": candidates, "selected": candidates[0]["method"],
                         "test_scores_used_for_selection": False}
            (output / "validation_selection.json").write_text(json.dumps(selection, indent=2) + "\n")
            lines += ["## 验证集候选排序（不使用测试分数）", ""]
            lines += [f"- {c['method']}: {100*c['validation_accuracy_mean']:.2f}%" for c in candidates]
            lines += ["", "选择仅用于提出下一轮候选，不构成未见数据集上的独立确认。", ""]
    (output / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    final_rows = [r for r in rows if r["method"] == "icml2023" or r["method"].endswith(f"_e{last}")]
    if final_rows:
        plot_summary(final_rows, config, output)
    return len(results), expected


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    generate_report(parser.parse_args().output)
