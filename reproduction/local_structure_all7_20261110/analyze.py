"""Compare seven-dataset ALL13 against fresh and historical GeoAnD predictions."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t
from sklearn.metrics import accuracy_score, f1_score


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def summarize(output):
    output = Path(output)
    config = json.loads((output / 'config.json').read_text())
    rows, old_rows, numeric_checks = [], [], []
    for dataset in config['datasets']:
        root = output / dataset
        features = json.loads((root / 'feature_reference.json').read_text())
        assert sha(features['path']) == features['file_sha256']
        for path, digest in features['provenance'].items():
            assert sha(path) == digest
        with np.load(root / 'evaluation_split.npz') as saved:
            labels = saved['labels'].copy()
            masks = {key: saved[key].astype(bool) for key in ('train', 'val', 'test')}
        for seed in config['seeds']:
            folder = root / f'seed{seed}'
            assert json.loads((folder / 'pair_audit.json').read_text())['passed']
            initial = []
            for variant in config['variants']:
                dest = folder / variant
                r = json.loads((dest / 'result.json').read_text())
                audit = json.loads((dest / 'audit.json').read_text())
                assert audit['passed'] and r['experiment_id'] == config['experiment_id']
                assert r['dataset'] == dataset and r['seed'] == seed and r['variant'] == variant
                assert r['epochs'] == config['epochs'] and r['anchors'] == 500
                assert r['graph_sha256'] == features['graph_sha256'] and r['split_sha256'] == features['split_sha256']
                assert r['details']['lr'] == .004 and not r['selection_uses_test']
                assert not r['details']['encoder_uses_class_labels'] and r['details']['negative_ratio'] == 1
                assert r['details']['positive_walk_pairs_per_epoch'] == 0
                assert sha(dest / 'model.pt') == r['checkpoint_sha256'] == audit['checkpoint_sha256']
                assert sha(dest / 'embeddings.npz') == r['payload_sha256'] == audit['payload_sha256']
                initial.append(r['shared_initial_sha256'])
                with np.load(dest / 'embeddings.npz') as saved:
                    assert saved['embedding'].shape == (len(labels), 8) and np.isfinite(saved['embedding']).all()
                    prediction = saved['tuned_predictions']
                    values = {}
                    for split in ('val', 'test'):
                        actual = dict(accuracy=accuracy_score(labels[masks[split]], prediction[masks[split]]),
                            macro_f1=f1_score(labels[masks[split]], prediction[masks[split]], average='macro', zero_division=0))
                        for metric, value in actual.items():
                            np.testing.assert_allclose(value, r['probes']['tuned'][split][metric], rtol=0, atol=1e-12)
                            values[f'{split}_{metric}'] = float(value*100)
                rows.append(dict(dataset=dataset, seed=seed, variant=variant, **values,
                    C=r['probes']['tuned']['C'], probe_converged=r['probes']['tuned']['converged'],
                    parameters=r['details']['trainable_parameters'], training_seconds=r['details']['training_seconds'],
                    peak_cuda_GiB=r['details']['peak_cuda_allocated_bytes']/1024**3))
                if variant == 'EDC' and seed < 3 and not config['smoke']:
                    numeric_checks.append(dict(dataset=dataset, seed=seed,
                        max_embedding_absolute_error=r['historical_embedding_max_error'],
                        predictions_identical=r['historical_predictions_identical']))
            assert len(set(initial)) == 1
            if seed < 3:
                old = json.loads((folder / 'historical.json').read_text())
                for path_key, hash_key in [('result', 'result_sha256'), ('embeddings', 'embeddings_sha256'), ('split', 'split_sha256')]:
                    assert sha(old[path_key]) == old[hash_key]
                values = {}
                with np.load(old['embeddings']) as saved:
                    prediction = saved['tuned_predictions']
                    for split in ('val', 'test'):
                        actual = dict(accuracy=accuracy_score(labels[masks[split]], prediction[masks[split]]),
                            macro_f1=f1_score(labels[masks[split]], prediction[masks[split]], average='macro', zero_division=0))
                        for metric, value in actual.items():
                            np.testing.assert_allclose(value, old['probes']['tuned'][split][metric], rtol=0, atol=1e-12)
                            values[f'{split}_{metric}'] = float(value*100)
                old_rows.append(dict(dataset=dataset, seed=seed, variant='GeoAnD_historical', **values))
    frame = pd.DataFrame(rows)
    assert len(frame) == config['expected']
    assert not frame.duplicated(['dataset', 'seed', 'variant']).any()
    frame.to_csv(output / 'per_seed.csv', index=False)
    old_frame = pd.DataFrame(old_rows)
    old_frame.to_csv(output / 'historical_per_seed.csv', index=False)
    metrics = ['val_accuracy', 'val_macro_f1', 'test_accuracy', 'test_macro_f1']
    def summarize_frame(f):
        result = []
        for (ds, variant), group in f.groupby(['dataset', 'variant'], sort=False):
            row = dict(dataset=ds, variant=variant, n=len(group))
            for metric in metrics:
                row[metric + '_mean'] = group[metric].mean()
                row[metric + '_std'] = group[metric].std(ddof=1)
            result.append(row)
        return pd.DataFrame(result)
    summary = summarize_frame(frame); summary.to_csv(output / 'summary.csv', index=False)
    subset = pd.concat([frame[frame.seed < 3], old_frame], ignore_index=True)
    summary3 = summarize_frame(subset); summary3.to_csv(output / 'three_seed_comparison.csv', index=False)
    pd.DataFrame(numeric_checks).to_csv(output / 'historical_replay_comparison.csv', index=False)
    deltas, paired = [], []
    for ds in config['datasets']:
        a = frame[(frame.dataset == ds) & (frame.variant == 'ALL13')].set_index('seed').sort_index()
        b = frame[(frame.dataset == ds) & (frame.variant == 'EDC')].set_index('seed').sort_index()
        for seed in config['seeds']:
            deltas.append(dict(dataset=ds, seed=seed, **{metric: a.loc[seed, metric]-b.loc[seed, metric] for metric in metrics}))
        for metric in metrics:
            delta = a[metric]-b[metric]; n=len(delta)
            sd = float(delta.std(ddof=1)) if n > 1 else None
            paired.append(dict(dataset=ds, metric=metric, mean_delta_pp=float(delta.mean()),
                std_delta_pp=sd, ci95_halfwidth=None if n < 2 else float(t.ppf(.975,n-1)*sd/np.sqrt(n)),
                wins=int((delta>1e-10).sum()), ties=int((delta.abs()<=1e-10).sum()), losses=int((delta < -1e-10).sum())))
    pd.DataFrame(deltas).to_csv(output / 'paired_per_seed.csv', index=False)
    pd.DataFrame(paired).to_csv(output / 'paired_summary.csv', index=False)
    average = frame.groupby(['seed','variant'])[metrics].mean().reset_index()
    average.to_csv(output / 'macro_dataset_per_seed.csv', index=False)
    lines = ['# ALL13 与 GeoAnD(ours)：七数据集比较', '',
        f"{'Smoke：仅2轮，不属于正式结果' if config['smoke'] else '正式400轮实验'}；{len(frame)} 次新训练；seed={config['seeds']}；500锚点。", '',
        '两组共用图、split0、锚点、共有权重初始化及训练协议。GeoAnD(ours) 为原始EDC；ALL13同时扩展主干和门控。',
        '输入仅图结构，输出8维；Adam lr=.004，edge BCE，最终epoch；训练集拟合标准化，验证集选LR C。',
        '各单元格为百分数的均值 ± 样本标准差。测试指标仅作最终比较，不据此调整方案。', '']
    lookup = {(r['dataset'], r['variant']): r for r in summary.to_dict('records')}
    def cell(row, metric):
        sd = row[metric+'_std']
        return f"{row[metric+'_mean']:.2f}" if not np.isfinite(sd) else f"{row[metric+'_mean']:.2f} ± {sd:.2f}"
    for split, title in [('test','测试集'), ('val','验证集')]:
        lines += [f'## {title}', '', '|数据集|GeoAnD Accuracy|ALL13 Accuracy|Δ百分点|GeoAnD Macro-F1|ALL13 Macro-F1|Δ百分点|',
                  '|---|---:|---:|---:|---:|---:|---:|']
        for ds in config['datasets']:
            b,a=lookup[ds,'EDC'],lookup[ds,'ALL13']
            acc,f1=split+'_accuracy',split+'_macro_f1'
            lines.append(f'|{ds}|{cell(b,acc)}|{cell(a,acc)}|{a[acc+"_mean"]-b[acc+"_mean"]:+.2f}|{cell(b,f1)}|{cell(a,f1)}|{a[f1+"_mean"]-b[f1+"_mean"]:+.2f}|')
        for variant in ('EDC','ALL13'):
            selected=average[average.variant==variant]
            lines.append(f'\n{variant} 七数据集等权平均 Accuracy：{selected[split+"_accuracy"].mean():.2f}%，Macro-F1：{selected[split+"_macro_f1"].mean():.2f}%。')
        lines.append('')
    lines += ['## 与原七数据集表对齐：仅seed0/1/2', '',
              '|数据集|历史GeoAnD测试Accuracy|本轮EDC测试Accuracy|ALL13测试Accuracy|历史GeoAnD测试Macro-F1|ALL13测试Macro-F1|',
              '|---|---:|---:|---:|---:|---:|']
    lookup3 = {(r['dataset'],r['variant']):r for r in summary3.to_dict('records')}
    for ds in config['datasets']:
        h,b,a=[lookup3[ds,v] for v in ('GeoAnD_historical','EDC','ALL13')]
        lines.append(f'|{ds}|{cell(h,"test_accuracy")}|{cell(b,"test_accuracy")}|{cell(a,"test_accuracy")}|{cell(h,"test_macro_f1")}|{cell(a,"test_macro_f1")}|')
    if numeric_checks:
        identical=sum(r['predictions_identical'] for r in numeric_checks)
        lines += ['',f'原GeoAnD逐seed预测重算通过；本轮EDC与历史预测完全一致：{identical}/{len(numeric_checks)}。',
                  '嵌入最大数值差及预测一致性逐项保存在 historical_replay_comparison.csv。']
    lines += ['', '## 配对变化与资源', '',
              '|数据集|测试Accuracy Δ|95% t 半宽|胜/平/负|', '|---|---:|---:|---|']
    for r in paired:
        if r['metric'] != 'test_accuracy':continue
        half='—' if r['ci95_halfwidth'] is None else f'{r["ci95_halfwidth"]:.2f}'
        lines.append(f'|{r["dataset"]}|{r["mean_delta_pp"]:+.2f}|{half}|{r["wins"]}/{r["ties"]}/{r["losses"]}|')
    lines += ['', '参数量：EDC=79,664；ALL13=84,784（增加5,120）。',
              f'已选择的tuned探针全部收敛：{bool(frame.probe_converged.all())}。',
              '五seed使用固定标签划分，置信区间为未做多重比较校正的探索性描述；不代表跨划分稳定性。',
              '特征同时进入主干和门控，本实验不能单独归因于某个指标或门控机制。',
              'Stationary与Degree在无向图冗余，常数列仍按原定义保留；详见各数据集特征记录。', '']
    (output / 'RESULTS.md').write_text('\n'.join(lines))
    complete=dict(completed=len(frame), expected=config['expected'], audit_passed=True, failure_count=0,
        smoke=config['smoke'], historical_prediction_checks=len(old_rows), selection_uses_test=False)
    (output / 'completion.json').write_text(json.dumps(complete,indent=2)+'\n')
    return frame


if __name__ == '__main__':
    parser=argparse.ArgumentParser();parser.add_argument('output',type=Path)
    summarize(parser.parse_args().output)
