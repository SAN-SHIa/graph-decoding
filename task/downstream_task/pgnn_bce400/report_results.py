"""Complete reporting and a single validation-only configuration selection."""
import csv
import json
from pathlib import Path
import numpy as np



def generate(output):
    output = Path(output)
    config = json.loads((output / 'config.json').read_text())
    results = []
    for ds in config['datasets']:
        for seed in config['seeds']:
            for method in config['methods']:
                path = output / ds / f'seed{seed}' / f'{method}.json'
                if path.exists():
                    r = json.loads(path.read_text())
                    if r['experiment_id'] != config['experiment_id']:
                        raise ValueError('Result identity mismatch')
                    results.append(r)
    expected = len(config['datasets']) * len(config['seeds']) * len(config['methods'])
    complete = len(results) == expected
    selection = dict(selected=None, candidates=[], rule='fixed .004/400; no method selection')
    selection['complete'] = complete
    (output / 'selection.json').write_text(json.dumps(selection, indent=2))
    rows = []
    lines = ['# 补充 P-GNN：固定 .004／400，纯边 BCE', '', f'完成 {len(results)}/{expected}。', '',
             '主指标 tuned：训练集标准化、验证选 C；author：不标准化、C=1。',
             '全部方法固定学习率与轮次，不进行方法筛选；BC额外有锚点特征，不是同输入消融。',
             '400 轮增加训练预算；本比较不代表同计算成本或统计显著优势。', '',
             '已有方法核验复用；P-GNN 变体以 config.json 为准。原生输出维数随图规模变化，8维适配仅在显式指定时运行。', '']
    native_dimensions = sorted({(r['dataset'], r['dimension']) for r in results
                                if r['method'].startswith('pgnn_native_edge_')})
    if native_dimensions:
        lines += ['P-GNN 原生维数：' + '、'.join(f'{ds}={dim}' for ds, dim in native_dimensions) + '。', '']
    for probe in ('tuned', 'author'):
        lines += [f'## {probe}（百分数，均值 ± 样本标准差）', '',
                  '| 数据集 | 方法 | n | 验证 Accuracy | 测试 Accuracy | 测试 Macro-F1 |',
                  '|---|---|---:|---:|---:|---:|']
        for ds in config['datasets']:
            for method in config['methods']:
                group = [r for r in results if r['dataset'] == ds and r['method'] == method]
                if not group:
                    continue
                row = dict(dataset=ds, method=method, probe=probe, runs=len(group))
                for split in ('val', 'test'):
                    for metric in ('accuracy', 'macro_f1'):
                        values = [r['probes'][probe][split][metric] for r in group]
                        row[f'{split}_{metric}_mean'] = float(np.mean(values))
                        row[f'{split}_{metric}_std'] = float(np.std(values, ddof=1)) if len(values) > 1 else 0.
                rows.append(row)
                lines.append(f"| {ds} | {method} | {len(group)} | {100*row['val_accuracy_mean']:.2f} | "
                             f"{100*row['test_accuracy_mean']:.2f} ± {100*row['test_accuracy_std']:.2f} | "
                             f"{100*row['test_macro_f1_mean']:.2f} ± {100*row['test_macro_f1_std']:.2f} |")
        lines.append('')
    if rows:
        with (output / 'summary.csv').open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    (output / 'REPORT.md').write_text('\n'.join(lines) + '\n')
    return len(results), expected


if __name__ == '__main__':
    import sys
    print(generate(sys.argv[1]))
