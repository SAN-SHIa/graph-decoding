"""Audit committed artifacts and summarize validation only, without test selection."""
import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t


def summarize(output):
    # Historical drivers add their own directories to sys.path; resolve our
    # sibling explicitly so their unrelated run.py cannot shadow this driver.
    spec = importlib.util.spec_from_file_location('all13_report_driver', Path(__file__).with_name('run.py'))
    driver = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(driver)
    VARIANTS, cases, sha, write = driver.VARIANTS, driver.cases, driver.sha, driver.write
    output = Path(output)
    config = json.loads((output / 'config.json').read_text())
    rows = []
    for task, dataset, seed, graph in cases(config['seeds']):
        folder = output / task / dataset / f'seed{seed}' / graph
        group = json.loads((folder / 'group_audit.json').read_text())
        assert group['passed']
        source = json.loads((folder / 'input.json').read_text())
        for path, digest in source['source_hashes'].items():
            assert sha(path) == digest
        for variant in VARIANTS:
            dest = folder / variant
            result = json.loads((dest / 'result.json').read_text())
            audit = json.loads((dest / 'audit.json').read_text())
            assert result['experiment_id'] == config['experiment_id'] and audit['passed']
            assert result['task'] == task and result['dataset'] == dataset and result['seed'] == seed
            assert result['variant'] == variant and result['graph'] == graph
            assert result['epochs'] == config[task + '_epochs']
            assert result['anchors'] == 500 and not result['selection_uses_test']
            assert sha(dest / 'model.pt') == audit['checkpoint_sha256'] == result['checkpoint_sha256']
            payload = dest / ('predictions.npz' if task == 'geometry' else 'embeddings.npz')
            assert sha(payload) == audit['payload_sha256'] == result['payload_sha256']
            for key in ('graph_sha256', 'split_sha256', 'positions_sha256'):
                assert result[key] == source[key]
            metric = result['val_dG'] if task == 'geometry' else result['probes']['tuned']['val']['accuracy']
            rows.append(dict(task=task, dataset=dataset, graph=graph, seed=seed, variant=variant,
                validation_metric=metric, parameters=result['parameters'],
                validation_macro_f1=None if task == 'geometry' else result['probes']['tuned']['val']['macro_f1'],
                probe_converged=None if task == 'geometry' else result['probes']['tuned']['converged'],
                training_seconds=result['training_seconds'],
                peak_cuda_GiB=result['peak_cuda_allocated_bytes'] / 1024**3))
    frame = pd.DataFrame(rows)
    assert len(frame) == config['expected'] and np.isfinite(frame.validation_metric).all()
    assert not frame.duplicated(['task', 'dataset', 'graph', 'seed', 'variant']).any()
    frame.to_csv(output / 'validation_runs.csv', index=False)
    summary = frame.groupby(['task', 'dataset', 'graph', 'variant'], sort=False).agg(
        count=('seed', 'count'), mean=('validation_metric', 'mean'), std=('validation_metric', 'std'),
        parameters=('parameters', 'first'), training_seconds=('training_seconds', 'mean')).reset_index()
    summary.to_csv(output / 'summary_by_condition.csv', index=False)
    aggregates = []
    for (variant, seed, task), group in frame.groupby(['variant', 'seed', 'task']):
        values = group.validation_metric.to_numpy()
        assert len(values) == (4 if task == 'geometry' else 2)
        value = float(np.exp(np.log(values).mean())) if task == 'geometry' else float(values.mean())
        aggregates.append(dict(variant=variant, seed=seed, task=task, validation_metric=value))
    aggregate_runs = pd.DataFrame(aggregates)
    aggregate_runs.to_csv(output / 'aggregate_per_seed.csv', index=False)
    aggregate = aggregate_runs.groupby(['task', 'variant']).validation_metric.agg(['count', 'mean', 'std']).reset_index()
    aggregate.to_csv(output / 'aggregate_validation.csv', index=False)
    paired = []
    for (task, dataset, graph), condition in frame.groupby(['task', 'dataset', 'graph']):
        pivot = condition.pivot(index='seed', columns='variant', values='validation_metric')
        for baseline in ('EDC', 'EDC_zero13'):
            delta = ((pivot[baseline] - pivot.ALL13) / pivot[baseline] * 100 if task == 'geometry'
                     else (pivot.ALL13 - pivot[baseline]) * 100)
            n = len(delta); sd = float(delta.std(ddof=1)) if n > 1 else None
            half = float(t.ppf(.975, n - 1) * sd / np.sqrt(n)) if n > 1 else None
            paired.append(dict(task=task, dataset=dataset, graph=graph, baseline=baseline,
                metric='dG relative reduction %' if task == 'geometry' else 'Accuracy change pp',
                mean=float(delta.mean()), std=sd, ci95_halfwidth=half,
                wins=int((delta > 1e-7).sum()), ties=int((delta.abs() <= 1e-7).sum()), losses=int((delta < -1e-7).sum())))
    pd.DataFrame(paired).to_csv(output / 'paired_validation.csv', index=False)
    def formatted(values, factor=1):
        mean = values.mean() * factor
        return f'{mean:.4f}' if len(values) == 1 else f'{mean:.4f} ± {values.std(ddof=1)*factor:.4f}'
    lines = ['# 全部结构指标同时输入：验证结果', '',
             f"{'Smoke（2轮，不属于正式结果）' if config['smoke'] else '正式实验'}：{len(frame)} 次新训练，{len(config['seeds'])} 个 seed，500 锚点。", '',
             'ALL13 同时向主干和两个门控提供全部13通道（12类指标，CI半径1/2分列）。',
             'EDC 是原3通道模型；EDC_zero13 使用相同13通道模型，新增10列为零。',
             '各组共用图、划分、锚点和旧参数初始化；两个13通道组完整初始化相同。',
             '零填充对照具有相同名义参数量，但额外输入不激活，不能视为相同有效容量。', '',
             '|设置|Geometry 验证 dG ×10⁻³|Cora 验证 Accuracy %|PubMed 验证 Accuracy %|平均下游 Accuracy %|',
             '|---|---:|---:|---:|---:|']
    for variant in VARIANTS:
        selected = frame[frame.variant == variant]
        a = aggregate_runs[aggregate_runs.variant == variant]
        lines.append('|'+variant+'|'+formatted(a[a.task == 'geometry'].validation_metric, 1000)+'|'+
            formatted(selected[selected.dataset == 'Cora'].validation_metric, 100)+'|'+
            formatted(selected[selected.dataset == 'PubMed'].validation_metric, 100)+'|'+
            formatted(a[a.task == 'downstream'].validation_metric, 100)+'|')
    lines += ['', '几何先按 seed 对四个条件取原始验证 dG 的几何均值；下游先取两数据集算术均值，再跨 seed 汇总样本标准差。', '',
              '## 参数与资源', '', '|任务|设置|参数量|平均训练秒|', '|---|---|---:|---:|']
    for (task, variant), group in frame.groupby(['task', 'variant'], sort=False):
        assert group.parameters.nunique() == 1
        lines.append(f'|{task}|{variant}|{int(group.parameters.iloc[0])}|{group.training_seconds.mean():.2f}|')
    lines += ['', '## ALL13 相对对照的同 seed 配对变化', '',
              '几何为相对误差降幅%，下游为Accuracy百分点；正数为改善。区间未做多重比较校正。', '',
              '|条件|对照|平均改善|95% t 半宽|胜/平/负|', '|---|---|---:|---:|---|']
    for p in paired:
        half = '—' if p['ci95_halfwidth'] is None else f"{p['ci95_halfwidth']:.3f}"
        lines.append(f"|{p['dataset']} {p['graph']}|{p['baseline']}|{p['mean']:.3f}|{half}|{p['wins']}/{p['ties']}/{p['losses']}|")
    lines += ['', '## 解释范围', '',
              '只使用验证指标比较；测试指标未用于实验组选型。不能将本实验归因于单独门控效果。',
              '复用已核验的历史结构特征/图/锚点缓存，所有模型重新训练。',
              '几何保留历史GPU scatter数值语义；细小差异不应视为稳定优势。',
              '各条件和逐seed数据见CSV；置信区间是探索描述，未校正重复验证集搜索。']
    (output / 'RESULTS.md').write_text('\n'.join(lines) + '\n')
    write(output / 'completion.json', dict(completed=len(frame), expected=config['expected'],
        audit_passed=True, failure_count=0, smoke=config['smoke'], selection_uses_test=False))
    return frame


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('output', type=Path)
    summarize(parser.parse_args().output)
