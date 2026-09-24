"""Complete reporting and a single validation-only configuration selection."""
import csv
import json
from pathlib import Path
import numpy as np


def choose(results, config):
    candidates = []
    for variant in config['variants']:
        for epoch in config['checkpoints']:
            method = f'{variant}_e{epoch}'
            vals = {ds: float(np.mean([r['probes']['tuned']['val']['accuracy'] for r in results
                                      if r['dataset'] == ds and r['method'] == method]))
                    for ds in config['datasets']}
            candidates.append(dict(method=method, epoch=epoch, validation_by_dataset=vals,
                                   validation_mean=float(np.mean(list(vals.values())))))
    selected = sorted(candidates, key=lambda c: (-c['validation_mean'], c['epoch'], c['method']))[0]
    return dict(selected=selected['method'], candidates=candidates)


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
    selection = choose(results, config) if complete else dict(selected=None, candidates=[])
    selection['complete'] = complete
    (output / 'selection.json').write_text(json.dumps(selection, indent=2))
    rows = []
    lines = ['# BC+位置直连：仅边 BCE', '', f'完成 {len(results)}/{expected}。', '',
             '主指标 tuned：训练集标准化、验证选 C；author：不标准化、C=1。',
             '只按验证分数选一个统一学习率与轮数。全部候选如实披露。',
             '400 轮增加训练预算；本比较不代表同计算成本或统计显著优势。', '',
             f"验证集选定配置：{selection['selected']}。", '']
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
    paired = []
    if complete and config['include_reference']:
        index = {(r['dataset'], r['seed'], r['method']): r for r in results}
        lines += ['## 选定配置 − ICML：主指标测试 Accuracy 差（百分点）', '']
        means = []
        for ds in config['datasets']:
            deltas = []
            for seed in config['seeds']:
                ours = index[ds, seed, selection['selected']]['probes']['tuned']['test']['accuracy']
                ref = index[ds, seed, 'icml2023']['probes']['tuned']['test']['accuracy']
                delta = 100 * (ours - ref)
                paired.append(dict(dataset=ds, seed=seed, selected_minus_icml_pp=delta))
                deltas.append(delta)
            means.append(float(np.mean(deltas)))
            lines.append(f'- {ds}: {np.mean(deltas):+.3f} pp；逐种子 {deltas}')
        lines += ['', f'四数据集等权平均差：{np.mean(means):+.3f} pp。',
                  f'全部数据集三种子均值领先：{all(d > 0 for d in means)}。', '']
    lines += ['## 旧 edge-only 200 轮复现检查', '']
    for r in results:
        replay = r['details'].get('historical_replay')
        if replay:
            delta = 100*(r['probes']['tuned']['test']['accuracy'] - replay['old_tuned_test_accuracy'])
            lines.append(f"- {r['dataset']} seed{r['seed']}: embedding max error "
                         f"{replay['embedding_max_absolute_error']:.6g}; 测试 Accuracy 差 {delta:+.4f} pp")
    (output / 'paired_differences.json').write_text(json.dumps(paired, indent=2))
    (output / 'REPORT.md').write_text('\n'.join(lines) + '\n')
    return len(results), expected


if __name__ == '__main__':
    import sys
    print(generate(sys.argv[1]))
