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
    lines = ["# BC＋位置直连精简实验", "", f"完成 {len(results)}/{expected} 项。", "",
             "固定100/200轮，4数据集×3种子，输出8维；两套LR均完整报告。",
             "六组：去缩放、线性直连、二者组合、组合再删中间图层、仅位置MLP、仅边目标。",
             "position_only不使用5维结构字段，末层非零初始化；其他线性直连末层零初始化。",
             "BC旧结果核验后复用；不覆盖旧结果。同轮数/采样预算不等于同计算成本。",
             "选择仅用200轮平均验证分数与参数量；0.5pp总体/2pp每数据集门槛不是统计非劣效证明。",
             "全部完成后才选候选，不按测试分数选方法、轮次或逐数据集配置。详见PLAN.md。", ""]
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
    lines += ["## 主指标配对差：BC − 精简组（百分点）", ""]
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
                        paired.append({"dataset": ds, "epoch": epoch, "seed": seed, "variant": variant,
                                       "bc_minus_variant_accuracy_pp": delta})
                if values:
                    lines.append(f"- {ds}, {epoch}轮, {other}: 均值 {np.mean(values):+.2f}; "
                                 f"BC胜 {sum(v > 0 for v in values)}/{len(values)}; "
                                 f"逐种子 {[round(v, 3) for v in values]}")
    selection = {"complete": len(results) == expected, "selected": None, "candidates": []}
    if len(results) == expected and config["include_reference"]:
        final_epoch = max(config["checkpoints"])
        baseline = {ds: np.mean([index[ds, f"bc_skip_e{final_epoch}", seed]["probes"]["tuned"]["val"]["accuracy"]
                                 for seed in config["seeds"]]) for ds in config["datasets"]}
        for variant in config["variants"]:
            vals = {ds: np.mean([index[ds, f"{variant}_e{final_epoch}", seed]["probes"]["tuned"]["val"]["accuracy"]
                                for seed in config["seeds"]]) for ds in config["datasets"]}
            delta = {ds: float(100 * (vals[ds] - baseline[ds])) for ds in config["datasets"]}
            parameters = index[config["datasets"][0], f"{variant}_e{final_epoch}", config["seeds"][0]]["details"]["trainable_parameters"]
            selection["candidates"].append({"variant": variant, "parameters": parameters,
                                           "validation_mean": float(np.mean(list(vals.values()))),
                                           "delta_pp": delta, "mean_delta_pp": float(np.mean(list(delta.values()))),
                                           "eligible": bool(np.mean(list(delta.values())) >= -.5 - 1e-10 and
                                                            min(delta.values()) >= -2. - 1e-10)})
        eligible = sorted([c for c in selection["candidates"] if c["eligible"]],
                          key=lambda c: (c["parameters"], -c["validation_mean"], c["variant"]))
        selection["selected"] = eligible[0]["variant"] if eligible else "bc_skip"
        lines += ["", "## 预声明验证集精简筛选", "", f"选择：{selection['selected']}。不是测试集最优声明。", ""]
        for c in selection["candidates"]:
            lines.append(f"- {c['variant']}: 参数{c['parameters']}; 验证均值差{c['mean_delta_pp']:+.3f}pp; "
                         f"逐数据集{c['delta_pp']}; 达门槛={c['eligible']}")
    (output / "selection.json").write_text(json.dumps(selection, indent=2), encoding="utf-8")
    (output / "paired_differences.json").write_text(json.dumps(paired, indent=2), encoding="utf-8")
    (output / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return len(results), expected


if __name__ == "__main__":
    import sys
    print(generate(sys.argv[1]))
