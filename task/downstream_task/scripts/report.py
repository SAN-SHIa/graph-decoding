"""Summarize completed runs without selecting models on test results."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
import argparse
import csv
import json
import os
from pathlib import Path

import numpy as np


def generate_report(output):
    output = Path(output)
    config = json.loads((output / "config.json").read_text())
    results = []
    for path in sorted(output.glob("*/seed*/*.json")):
        result = json.loads(path.read_text())
        if "probes" in result:
            results.append(result)
    expected = len(config["datasets"]) * len(config["methods"]) * len(config["seeds"])
    summary = []
    for dataset in config["datasets"]:
        for method in config["methods"]:
            subset = [r for r in results if r["dataset"] == dataset and r["method"] == method]
            if not subset:
                continue
            for probe in ("author", "tuned"):
                values = {metric: np.array([r["probes"][probe]["test"][metric] for r in subset])
                          for metric in ("accuracy", "macro_f1")}
                row = {"dataset": dataset, "method": method, "probe": probe, "runs": len(subset),
                       "seeds": ",".join(str(r["seed"]) for r in subset),
                       "dimension": subset[0]["dimension"],
                       "parameters": subset[0]["details"]["trainable_parameters"],
                       "representation_seconds_mean": np.mean([r["representation_seconds"] for r in subset]),
                       "lr_nonconverged_runs": sum(not r["probes"][probe]["converged"] for r in subset)}
                for metric, array in values.items():
                    row[f"{metric}_mean"] = float(array.mean())
                    row[f"{metric}_std"] = float(array.std(ddof=1)) if len(array) > 1 else 0.0
                summary.append(row)
    if summary:
        with (output / "summary.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(summary[0]))
            writer.writeheader()
            writer.writerows(summary)
    lines = ["# 无节点属性的冻结表示分类实验", "",
             f"完成 {len(results)}/{expected} 个数据集—种子—方法组合。",
             "完整性：" + ("全部完成。" if len(results) == expected else "尚未完成，以下仅是已有结果。"), "",
             "## 实验条件", "",
             "- 图：真实关系边，最大连通分量；原始节点属性全部删除。",
             "- 分类划分：Planetoid 公开划分随最大连通分量过滤；其他数据每类 20 训练、30 验证、其余测试。",
             f"- 种子：{config['seeds']}；划分种子固定为 {config['split_seed']}。标准差反映模型/地标随机性，不是跨划分置信区间。",
             f"- ICML：{config['landmarks']} 个地标，{config['dim']} 维，保留作者数值恢复算法；没有编码器训练。",
             f"- GNN/ours：{config['dim']} 维、{config['epochs']} 轮相同的无标签边重构目标，最后一轮冻结；分类标签不进入编码器。",
             "- 所有普通 GNN 使用相同的五个结构派生输入字段；legacy ours 以两个字段为主干、三个字段缩放；ours_uniform3 首层使用全部五个字段且每层缩放。",
             "- 所有可见边参与编码器训练是传导式节点分类设置；这些实验不构成链接预测效果验证。",
             "- GNN 自监督训练是本项目的适配，不是原作者第 5.2 节使用的训练过程。", ""]
    if "improvement_protocol" in config:
        lines[lines.index(next(line for line in lines if line.startswith("- GNN/ours：")))] = (
            f"- 学习方法输出{config['dim']}维、固定{config['epochs']}轮；C/BC及游走对照用边+多跳目标，其他组用边目标。")
        lines[lines.index(next(line for line in lines if line.startswith("- 所有普通 GNN 使用")))] = (
            "- A/C及历史参照使用原五字段信息；B/BC及位置对照增加500地标距离输入。各组参数与计算量不同。")
        lines += ["- 本轮主指标：标准化、验证集选择C的LR测试Accuracy；Macro-F1与作者LR均完整报告。",
                  "- 首轮无编码器超参数搜索；方案D未运行。地标仅来自图结构，不使用ICML输出。",
                  "- 每轮正对总量固定；联合目标用约一半边对、一半2/4/8步游走对，各有同量负例。",
                  "- 位置预处理在同种子内缓存，每个位置方法的报告时间均包含该预处理成本。",
                  "- 硬件共享负载较高，计时只作运行记录；详细预先固定方案见IMPROVEMENT_PLAN.md。", ""]
    for probe, title in (("author", "作者分类器设置：原始表示、C=1、max_iter=1000"),
                         ("tuned", "补充公平评估：仅用训练集标准化，验证集选择 C")):
        lines += [f"## {title}", "", "指标为测试集百分数：均值 ± 样本标准差。", "",
                  "| 数据集 | 方法 | 次数 | Accuracy | Macro-F1 | 表示计算秒 | LR未收敛次数 |",
                  "|---|---|---:|---:|---:|---:|---:|"]
        for row in summary:
            if row["probe"] != probe:
                continue
            acc = f"{100*row['accuracy_mean']:.2f} ± {100*row['accuracy_std']:.2f}"
            f1 = f"{100*row['macro_f1_mean']:.2f} ± {100*row['macro_f1_std']:.2f}"
            lines.append(f"| {row['dataset']} | {row['method']} | {row['runs']} | {acc} | {f1} | "
                         f"{row['representation_seconds_mean']:.1f} | {row['lr_nonconverged_runs']} |")
        lines.append("")
    lines += ["## ours 系列的配对差值", "",
              "以下使用补充标准化分类器，单位为 Accuracy 百分点。", ""]
    for dataset in config["datasets"]:
        by_method = {(r["method"], r["seed"]): r for r in results if r["dataset"] == dataset}
        comparisons = (("ours", "sage", "legacy ours - GraphSAGE"),
                       ("ours_uniform3", "ours", "uniform3 - legacy ours"),
                       ("ours_uniform3", "sage", "uniform3 - GraphSAGE"))
        if "improvement_protocol" in config:
            comparisons += (("a_stable", "ours_uniform3", "A - uniform3"),
                            ("b_landmark", "ours", "B - ours"),
                            ("c_walk", "ours", "C - ours"),
                            ("bc_landmark_walk", "b_landmark", "BC - B"),
                            ("bc_landmark_walk", "c_walk", "BC - C"),
                            ("b_landmark", "control_landmark_sage", "B - positional SAGE"),
                            ("bc_landmark_walk", "control_landmark_sage_walk", "BC - positional SAGE+walk"))
        pieces = []
        for left, right, label in comparisons:
            differences = []
            for seed in config["seeds"]:
                if (left, seed) in by_method and (right, seed) in by_method:
                    differences.append(100 * (
                        by_method[left, seed]["probes"]["tuned"]["test"]["accuracy"]
                        - by_method[right, seed]["probes"]["tuned"]["test"]["accuracy"]))
            if differences:
                pieces.append(f"{label} {np.mean(differences):+.2f} "
                              f"({sum(d > 0 for d in differences)}/{len(differences)} seeds > 0)")
        if pieces:
            lines.append(f"- {dataset}: " + "；".join(pieces) + "。")
    lines += ["", "## 解释范围", "",
              "真实网络的分类结果评估结构表示的预测价值，不验证真实隐含坐标的恢复误差。",
              ("各改进组的目标与输入遵循固定方案；ICML是构造式恢复算法。" if "improvement_protocol" in config else
               "普通 GNN 和 ours 采用相同自监督目标；ICML 是构造式恢复算法，表示生成方式不同。"),
              "原生 ours 没有地标身份输入；ICML 的地标和全局最短路提供了不同的结构归纳偏置。",
              "学习方法使用固定训练预算而未逐方法穷尽调参；结果不能作为各架构最佳性能或普遍优劣结论。",
              "作者分类器对表示尺度敏感；未收敛警告已保留，应同时查看补充标准化评估。", "",
              "作者代码、版本与说明位于 ../../reference/；详细结果包含每轮损失、预测、检查点与环境信息。"]
    (output / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    if summary:
        plot_summary(summary, config, output)
    return summary


def plot_summary(summary, config, output):
    os.environ["MPLCONFIGDIR"] = str(output / "matplotlib_cache")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(len(config["datasets"]), 2, figsize=(14, 3.5 * len(config["datasets"])),
                             squeeze=False, constrained_layout=True)
    for i, dataset in enumerate(config["datasets"]):
        for j, probe in enumerate(("author", "tuned")):
            rows = [r for r in summary if r["dataset"] == dataset and r["probe"] == probe]
            ax = axes[i, j]
            labels = [r["method"] for r in rows]
            colors = ["#d9902f" if r["method"] == "ours_uniform3" else "#c95536" if r["method"] == "ours" else "#247b7b" if r["method"] == "icml2023"
                      else "#70859c" for r in rows]
            ax.barh(labels, [100*r["accuracy_mean"] for r in rows],
                    xerr=[100*r["accuracy_std"] for r in rows], color=colors, capsize=3)
            ax.invert_yaxis()
            ax.set_xlim(0, 100)
            ax.set_title(f"{dataset} | {'Author LR' if probe == 'author' else 'Train-scaled, validation-tuned LR'}")
            ax.set_xlabel("Test accuracy (%)")
            ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(output / "accuracy.png", dpi=160)
    fig.savefig(output / "accuracy.pdf")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    generate_report(parser.parse_args().output)
