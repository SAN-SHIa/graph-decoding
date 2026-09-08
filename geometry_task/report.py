"""Report both literal coordinate error and train-calibrated shape error."""
import argparse
import csv
import json
import os
from pathlib import Path

import numpy as np


def generate_report(output):
    output = Path(output)
    config = json.loads((output/'config.json').read_text())
    results = [json.loads(p.read_text()) for p in sorted(output.glob('*/seed*/*.json'))]
    expected = len(config['datasets'])*len(config['graphs'])*len(config['seeds'])*6
    rows = []
    for dataset in config['datasets']:
        for graph in config['graphs']:
            for objective in config['objectives']:
                for method in config['methods']:
                    rr = [r for r in results if (r['dataset'], r['graph'], r['objective'], r['method'])
                          == (dataset, graph, objective, method)]
                    if not rr:
                        continue
                    row = dict(dataset=dataset, graph=graph, objective=objective, method=method,
                               runs=len(rr), seeds=','.join(str(r['seed']) for r in rr))
                    for key in rr[0]['metrics']:
                        a = [r['metrics'][key] for r in rr]
                        row[key+'_mean'] = float(np.mean(a))
                        row[key+'_std'] = float(np.std(a, ddof=1)) if len(a)>1 else 0.0
                    rows.append(row)
    if rows:
        with (output/'summary.csv').open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    lines = ['# 同图、同模型、同预算：坐标 dG 与边重构监督对照', '',
             f'完成 {len(results)}/{expected} 组；'+('全部完成。' if len(results)==expected else '以下为部分结果。'), '',
             f"数据集 {config['datasets']}；图 {config['graphs']}；种子 {config['seeds']}；每组 {config['epochs']} 轮。",
             '同一数据集/图在所有训练种子和方法间固定。每个模型的两种监督共享初始化、优化器、dropout随机流、输入和二维输出头。',
             'dG 使用固定70%训练节点的坐标（实际比例见配置）；边重构不接收坐标或划分。全图结构可见。',
             '坐标只用于构图、dG训练及训练后的几何评价。类别标签不参与本实验。', '',
             '## 未见坐标节点的几何误差', '',
             '指标越低越好，均值 ± 样本标准差。刚性误差仅用训练节点拟合旋转/反射，不允许平移/缩放。',
             '相似变换也仅在训练节点拟合，额外允许平移和统一尺度；NMSE用测试坐标总方差归一化，约1相当于常数预测。',
             'NMSE不是分类准确率；相似变换是评价校准，不更新GNN，也不是仿射/非线性解码器。', '',
             '| 数据集 | 图 | 监督 | 模型 | 次数 | 测试刚性 MSE | 测试相似变换 NMSE | 测试 dG（独立对齐） |',
             '|---|---|---|---|---:|---:|---:|---:|']
    for r in rows:
        def cell(key):
            return f"{r[key+'_mean']:.5g} ± {r[key+'_std']:.3g}"
        lines.append(f"| {r['dataset']} | {r['graph']} | {r['objective']} | {r['method']} | {r['runs']} | "
                     f"{cell('test_rigid_mse')} | {cell('test_similarity_nmse')} | {cell('test_dg')} |")
    lines += ['', '## ours 相对基线的配对差值', '',
              '差值 = ours误差 − 基线误差；负值表示ours更好。列出严格刚性误差和尺度校准误差，避免择优报告。', '',
              '| 数据集/图 | 基线 | 监督 | 刚性 MSE 差值 | ours胜出 | 相似 NMSE 差值 | ours胜出 |',
              '|---|---|---|---:|---:|---:|---:|']
    paired = []
    for dataset in config['datasets']:
        for graph in config['graphs']:
            lookup = {(r['method'], r['objective'], r['seed']): r for r in results
                      if r['dataset']==dataset and r['graph']==graph}
            for baseline in ['sage', 'gat']:
                for objective in config['objectives']:
                    diffs = {k: [] for k in ['test_rigid_mse', 'test_similarity_nmse']}
                    for seed in config['seeds']:
                        a, b = lookup.get(('ours', objective, seed)), lookup.get((baseline, objective, seed))
                        if a and b:
                            for metric in diffs:
                                diffs[metric].append(a['metrics'][metric]-b['metrics'][metric])
                    if not diffs['test_rigid_mse']:
                        continue
                    r = dict(dataset=dataset, graph=graph, baseline=baseline, objective=objective)
                    cells = []
                    for metric, values in diffs.items():
                        r[metric+'_delta_mean'] = float(np.mean(values))
                        r[metric+'_wins'] = sum(v<0 for v in values)
                        cells += [f'{np.mean(values):+.5g}', f'{sum(v<0 for v in values)}/{len(values)}']
                    paired.append(r)
                    lines.append(f'| {dataset}/{graph} | {baseline} | {objective} | '+' | '.join(cells)+' |')
    if paired:
        with (output/'paired_comparisons.csv').open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(paired[0]))
            writer.writeheader(); writer.writerows(paired)
    lines += ['', '## 解释边界', '',
              '- 本实验测试监督目标变化是否改变架构的相对表现；没有节点分类，不直接证明真实网络分类变化的因果机制。',
              '- 同一模型内部只更换损失及其必要监督数据；跨模型参数量不完全一致，记录在各JSON中。',
              '- 固定100轮/学习率是共同预算，不代表各方法充分调参后的最佳表现；两种损失的数值不能直接比较。',
              '- 图固定且全图可见，测试集合只隐藏坐标；不是未见图泛化或未见边预测。',
              '- 原始dG对平移与尺度敏感；若只在相似变换后恢复良好，说明形状有用但未恢复绝对坐标尺度。',
              '- 训练节点拟合对齐的测试误差为主；test_dg使用测试点重新找最优正交对齐，只作与原dG定义的补充对照。',
              '- 原始坐标没有中心化或尺度标准化；不同数据集的原始MSE不可直接横向比较。',
              '- 所有模型使用相同无向图。KNN对称化；统计量使用邻接特征向量中心性，保留原生截断和标准化。',
              '', '完整配置、数据/划分、源代码快照、模型权重、每轮损失和原始表示均保存。']
    (output/'REPORT.md').write_text('\n'.join(lines)+'\n')
    if rows:
        plot(output, config, rows, results)


def plot(output, config, rows, results):
    os.environ['MPLCONFIGDIR'] = str(output/'matplotlib_cache')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    combinations = [(d, g) for d in config['datasets'] for g in config['graphs']]
    fig, axes = plt.subplots(len(combinations), 2, figsize=(11, 3*len(combinations)), squeeze=False,
                             constrained_layout=True)
    colors = ['#c95536', '#4477aa', '#228833']
    for i, (dataset, graph) in enumerate(combinations):
        for j, metric in enumerate(['test_rigid_mse', 'test_similarity_nmse']):
            ax = axes[i,j]
            for mi, method in enumerate(config['methods']):
                subset = [next((r for r in rows if (r['dataset'],r['graph'],r['method'],r['objective'])
                               ==(dataset,graph,method,obj)), None) for obj in config['objectives']]
                if any(r is None for r in subset):
                    continue
                xx = np.arange(2)+(mi-1)*.23
                ax.bar(xx, [r[metric+'_mean'] for r in subset], width=.22, label=method,
                       yerr=[r[metric+'_std'] for r in subset], capsize=3, color=colors[mi])
            ax.set_xticks([0,1], ['Coordinate dG', 'Edge BCE'])
            ax.set_title(f'{dataset} / {graph}')
            ax.set_ylabel('Test rigid MSE' if j==0 else 'Test similarity NMSE')
            ax.set_yscale('symlog', linthresh=.001)
            if i==0 and j==0:
                ax.legend()
    fig.savefig(output/'geometry_comparison.png', dpi=150)
    fig.savefig(output/'geometry_comparison.pdf')
    plt.close(fig)
    for dataset, graph in combinations:
        data_path = output/f'{dataset}_{graph}'/'data.npz'
        if not data_path.exists():
            continue
        with np.load(data_path) as data:
            x, test = data['coordinates'], data['test']
        seed = config['seeds'][0]
        fig, axes = plt.subplots(2, 4, figsize=(14, 7), constrained_layout=True)
        for oi, objective in enumerate(config['objectives']):
            for mi, method in enumerate(['truth']+config['methods']):
                ax=axes[oi,mi]
                if method=='truth':
                    z=x
                else:
                    path=output/f'{dataset}_{graph}'/f'seed{seed}'/f'{method}_{objective}.npz'
                    if not path.exists():
                        ax.set_visible(False); continue
                    with np.load(path) as saved:
                        z=saved['similarity_aligned']
                ax.scatter(z[test,0], z[test,1], c=x[test,0], s=3, cmap='viridis', rasterized=True)
                ax.set_title(f'{objective} | {method}')
                ax.set_aspect('equal', adjustable='datalim')
        fig.suptitle(f'{dataset}/{graph}, seed {seed}: test nodes, train-fitted similarity alignment')
        fig.savefig(output/f'{dataset}_{graph}_reconstruction.png', dpi=140)
        plt.close(fig)


if __name__ == '__main__':
    p=argparse.ArgumentParser()
    p.add_argument('output', type=Path)
    generate_report(p.parse_args().output)
