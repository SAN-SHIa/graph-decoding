"""Complete, dimension-explicit reporting; no test-based candidate selection."""
import csv
import json
from pathlib import Path
import numpy as np


def generate(output):
    output = Path(output)
    config = json.loads((output / "config.json").read_text())
    results = []
    for ds in config["datasets"]:
        for seed in config["seeds"]:
            for method in config["methods"]:
                path = output / ds / f"seed{seed}" / (method + ".json")
                if path.exists():
                    value = json.loads(path.read_text())
                    if value["experiment_id"] != config["experiment_id"]:
                        raise ValueError(f"Incompatible result: {path}")
                    results.append(value)
    expected = len(config["datasets"]) * len(config["seeds"]) * len(config["methods"])
    rows = []
    for ds in config["datasets"]:
        for method in config["methods"]:
            subset = [r for r in results if r["dataset"] == ds and r["method"] == method]
            if not subset:
                continue
            for probe in ("tuned", "author"):
                row = {"dataset": ds, "method": method, "probe": probe, "runs": len(subset),
                       "dimension": subset[0]["dimension"],
                       "parameters": subset[0]["details"]["trainable_parameters"],
                       "nonconverged_runs": sum(not r["probes"][probe]["converged"] for r in subset),
                       "representation_seconds_mean": float(np.mean([r["representation_seconds"] for r in subset]))}
                for split in ("val", "test"):
                    for metric in ("accuracy", "macro_f1"):
                        values = [r["probes"][probe][split][metric] for r in subset]
                        row[f"{split}_{metric}_mean"] = float(np.mean(values))
                        row[f"{split}_{metric}_std"] = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
                rows.append(row)
    if rows:
        with (output / "summary.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    lines = ["# P-GNN 与 BC＋位置直连对照", "", f"完成 {len(results)}/{expected} 项。", "",
             "官方P-GNN架构在当前图结构-only、冻结表示节点分类协议下的适配，不是原论文任务复现。",
             "固定锚点（作者支持的permute_no）、固定100/200轮；原生K维保留，8维投影另标适配版。",
             "native_edge使用边目标；native_bc/8d_bc使用相同边＋游走目标。所有结果并列，不择差报告。",
             "BC复用之前结果，并重新核对图/划分和两套探针；同轮数不等于同计算成本。",
             "仅三个随机种子、同一划分、已用于开发的数据集。完整配置和局限见 PLAN.md。", ""]
    for probe in ("tuned", "author"):
        lines += [f"## {probe}：测试分数（%，均值 ± 样本标准差）", "",
                  "| 数据集 | 方法 | n | 维数 | Accuracy | Macro-F1 | 验证Accuracy | 参数 |",
                  "|---|---|---:|---:|---:|---:|---:|---:|"]
        for r in rows:
            if r["probe"] == probe:
                lines.append(f"| {r['dataset']} | {r['method']} | {r['runs']} | {r['dimension']} | "
                             f"{100*r['test_accuracy_mean']:.2f} ± {100*r['test_accuracy_std']:.2f} | "
                             f"{100*r['test_macro_f1_mean']:.2f} ± {100*r['test_macro_f1_std']:.2f} | "
                             f"{100*r['val_accuracy_mean']:.2f} | {r['parameters']} |")
        lines.append("")
    index = {(r["dataset"], r["method"], r["seed"]): r for r in results}
    paired = []
    lines += ["## 主指标配对差：BC − P-GNN（百分点）", ""]
    for ds in config["datasets"]:
        for epoch in config["checkpoints"]:
            ours = f"bc_skip_e{epoch}"
            for variant in config["variants"]:
                other = f"{variant}_e{epoch}"
                values = []
                for seed in config["seeds"]:
                    if (ds, ours, seed) in index and (ds, other, seed) in index:
                        delta = 100 * (index[ds, ours, seed]["probes"]["tuned"]["test"]["accuracy"] -
                                       index[ds, other, seed]["probes"]["tuned"]["test"]["accuracy"])
                        values.append(delta)
                        paired.append({"dataset": ds, "epoch": epoch, "seed": seed, "pgnn": variant,
                                       "bc_minus_pgnn_accuracy_pp": delta})
                if values:
                    lines.append(f"- {ds}, {epoch}轮, {other}: 均值 {np.mean(values):+.2f}; "
                                 f"BC胜 {sum(v > 0 for v in values)}/{len(values)}; "
                                 f"逐种子 {[round(v, 3) for v in values]}")
    (output / "paired_differences.json").write_text(json.dumps(paired, indent=2), encoding="utf-8")
    (output / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return len(results), expected


if __name__ == "__main__":
    import sys
    print(generate(sys.argv[1]))
