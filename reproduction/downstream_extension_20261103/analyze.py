"""Audit saved predictions and join the historical and new node classification tables."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, f1_score

ROOT = Path(__file__).resolve().parents[2]
OUTPUTS = ROOT / 'task/downstream_task/outputs'
OLD = OUTPUTS / 'pgnn_bce400_20260920'
NEW = OUTPUTS / 'extension7_final_20261103'
DEST = OUTPUTS / 'extension7_comparison_20261103'
METHODS = {
    'GCN': 'gcn_e400', 'GAT': 'gat_e400', 'GIN': 'gin_e400',
    'GraphSAGE': 'sage_e400', 'PNA': 'pna_e400', 'PGNN': 'pgnn_native_edge_e400',
    'ICML 2023': 'icml2023', 'ours(pre v1)': 'ours_e400',
    'ours(pre v2)': 'ours_uniform3_e400', 'GeoAnD(ours)': 'edge_lr004_e400',
}
DATASETS = {'Cora': 'Cora', 'CiteSeer': 'CiteSeer', 'PubMed': 'PubMed',
            'Photo': 'Amazon Photo', 'Computers': 'Amazon Computers',
            'CS': 'Coauthor CS', 'Physics': 'Coauthor Physics'}
ADDED = ('Computers', 'CS', 'Physics')


def write_csv(path, rows):
    with path.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    completed = json.loads((NEW / 'completion.json').read_text())
    assert completed['completed'] == completed['expected'] == 90, completed
    assert completed['failure_count'] == 0 and completed['audit_passed'], completed
    configs = {source: json.loads((source / 'config.json').read_text()) for source in (OLD, NEW)}
    for config in configs.values():
        assert config['seeds'] == [0, 1, 2] and config['split_seed'] == 0
        assert config['max_pairs'] == 50000 and 400 in config['checkpoints']
    rows, artifacts, metadata = [], [], {}
    for dataset in DATASETS:
        source = NEW if dataset in ADDED else OLD
        for seed in range(3):
            folder = source / dataset / f'seed{seed}'
            meta = json.loads((folder / 'dataset.json').read_text())
            assert not meta['original_attributes_used'] and meta['largest_connected_component']
            if dataset in metadata:
                assert meta == metadata[dataset]
            metadata[dataset] = meta
            with np.load(folder / 'evaluation_split.npz') as split:
                y = split['labels']
                masks = {k: split[k].astype(bool) for k in ('train', 'val', 'test')}
            assert not np.any(sum(m.astype(int) for m in masks.values()) > 1)
            for label, method in METHODS.items():
                result_path = folder / f'{method}.json'
                result = json.loads(result_path.read_text())
                assert result['experiment_id'] == configs[source]['experiment_id']
                assert result['graph_sha256'] == meta['graph_sha256']
                assert result['dataset'] == dataset and result['seed'] == seed
                assert result['method'] == method and not result['original_attributes_used']
                if method != 'icml2023':
                    details = result['details']
                    assert details['epochs'] == 400 and details['lr'] == .004
                    assert not details['encoder_uses_class_labels']
                    assert details.get('positive_walk_pairs_per_epoch', 0) == 0
                embedding_path = folder / f'{method}_embeddings.npz'
                with np.load(embedding_path) as saved:
                    embedding = saved['embedding']
                    assert embedding.shape == (len(y), result['dimension'])
                    assert np.isfinite(embedding).all()
                    predictions = saved['tuned_predictions']
                    assert predictions.shape == y.shape
                    values = {}
                    for split_name in ('val', 'test'):
                        mask = masks[split_name]
                        actual = dict(accuracy=accuracy_score(y[mask], predictions[mask]),
                                      macro_f1=f1_score(y[mask], predictions[mask],
                                                        average='macro', zero_division=0))
                        for metric, score in actual.items():
                            np.testing.assert_allclose(score, result['probes']['tuned'][split_name][metric],
                                                       rtol=0, atol=1e-12)
                            values[f'{split_name}_{metric}'] = score * 100
                rows.append(dict(dataset=dataset, label=label, method=method, seed=seed,
                                 dimension=result['dimension'], **values, source=str(result_path)))
                artifacts.append(dict(result=str(result_path), result_sha256=sha(result_path),
                                      embeddings_sha256=sha(embedding_path)))
    assert len(rows) == 210
    summary = []
    for dataset in DATASETS:
        for label, method in METHODS.items():
            group = [r for r in rows if r['dataset'] == dataset and r['method'] == method]
            row = dict(dataset=dataset, label=label, method=method, runs=len(group))
            assert len(group) == 3
            for metric in ('accuracy', 'macro_f1'):
                values = [r[f'test_{metric}'] for r in group]
                row[f'{metric}_mean'] = float(np.mean(values))
                row[f'{metric}_std'] = float(np.std(values, ddof=1))
            summary.append(row)
    lookup = {(r['dataset'], r['method']): r for r in summary}
    deltas = []
    for dataset in DATASETS:
        ours = [r for r in rows if r['dataset'] == dataset and r['label'] == 'GeoAnD(ours)']
        for label, method in METHODS.items():
            if label == 'GeoAnD(ours)':
                continue
            for seed in range(3):
                baseline = next(r for r in rows if r['dataset'] == dataset
                                and r['method'] == method and r['seed'] == seed)
                our = next(r for r in ours if r['seed'] == seed)
                deltas.append(dict(dataset=dataset, baseline=label, seed=seed,
                                   accuracy_delta_pp=our['test_accuracy'] - baseline['test_accuracy'],
                                   macro_f1_delta_pp=our['test_macro_f1'] - baseline['test_macro_f1']))
    lines = ['# 七数据集节点分类结果', '',
             '新增三个数据集的90项结果全部完成并通过阶段审计；合并原四数据集120项历史结果。',
             '本报告从210份保存预测重算测试指标。Accuracy / Macro-F1 单位为%，均值±样本标准差（3个种子，ddof=1）。', '',
             '输入只有图结构；编码器不使用原始属性或类别标签，冻结表示后做线性分类。',
             '训练集拟合标准化，验证集选择逻辑回归C；九种学习模型固定lr=0.004、400轮。',
             '固定划分seed=0、运行seed=0/1/2；新增数据集每类20训练/30验证，测试集不参与模型选择。', '',
             '| 新增数据集 | 最大连通分量节点 | 无向边 | 类别 | 训练/验证/测试 | PGNN维数 |',
             '|---|---:|---:|---:|---|---:|']
    for ds in ADDED:
        meta = metadata[ds]
        dimension = next(r['dimension'] for r in rows if r['dataset'] == ds and r['label'] == 'PGNN')
        sizes = '/'.join(str(meta['split_sizes'][k]) for k in ('train', 'val', 'test'))
        lines.append(f"| {DATASETS[ds]} | {meta['nodes']} | {meta['undirected_edges']} | {meta['classes']} | {sizes} | {dimension} |")
    for selected, title in [(ADDED, '新增三数据集'), (tuple(DATASETS), '完整七数据集')]:
        for metric, metric_label in [('accuracy', 'Accuracy'), ('macro_f1', 'Macro-F1')]:
            lines += ['', f'## {title}：{metric_label}', '',
                      '| Method | ' + ' | '.join(DATASETS[d] for d in selected) + ' |',
                      '|---|' + '---:|' * len(selected)]
            for label, method in METHODS.items():
                cells = []
                for ds in selected:
                    row = lookup[ds, method]
                    cell = f"{row[metric + '_mean']:.2f} ± {row[metric + '_std']:.2f}"
                    best = max(lookup[ds, m][metric + '_mean'] for m in METHODS.values())
                    cells.append('**' + cell + '**' if row[metric + '_mean'] == best else cell)
                lines.append('| ' + label + ' | ' + ' | '.join(cells) + ' |')
    lines += ['', '## 新增数据集比较', '']
    for ds in ADDED:
        ours = lookup[ds, METHODS['GeoAnD(ours)']]
        candidates = [r for r in summary if r['dataset'] == ds and r['label'] != 'GeoAnD(ours)']
        best = max(candidates, key=lambda r: r['accuracy_mean'])
        delta = ours['accuracy_mean'] - best['accuracy_mean']
        icml_delta = ours['accuracy_mean'] - lookup[ds, 'icml2023']['accuracy_mean']
        wins = sum(r['accuracy_delta_pp'] > 0 for r in deltas
                   if r['dataset'] == ds and r['baseline'] == 'ICML 2023')
        lines.append(f"- {DATASETS[ds]}：GeoAnD Accuracy {ours['accuracy_mean']:.2f}%，"
                     f"相对最高非GeoAnD均值（{best['label']}）{delta:+.2f}个百分点；"
                     f"相对ICML 2023 {icml_delta:+.2f}个百分点，逐种子胜出{wins}/3。")
    lines += ['', '标准差仅反映同一划分的训练/地标随机性，不代表跨划分稳定性或统计显著性。',
              'GeoAnD与ICML使用500地标；PGNN保持原生维数。方法输入与计算成本并非完全相同。',
              '原四数据集保留用户表格对应的历史结果，本轮仅重训新增数据集。', '',
              f'历史来源：{OLD}', f'新增来源：{NEW}', '']
    DEST.mkdir(parents=True, exist_ok=True)
    write_csv(DEST / 'per_seed.csv', rows)
    write_csv(DEST / 'summary.csv', summary)
    write_csv(DEST / 'paired_deltas.csv', deltas)
    (DEST / 'REPORT.md').write_text('\n'.join(lines), encoding='utf-8')
    (DEST / 'audit.json').write_text(json.dumps(dict(passed=True, prediction_checks=len(rows),
        new_results=90, historical_results=120, protocol='tuned_fixed_split_seed0_runs012_lr004_e400',
        new_completion=completed, artifacts=artifacts), indent=2), encoding='utf-8')
    print(DEST / 'REPORT.md')


if __name__ == '__main__':
    main()
