"""Validation-only budget recommendation for the five-seed anchor experiment.

The tolerance grid is a post-hoc preference analysis, not a preregistered test.
Run with the project's .venv/bin/python (NumPy and SciPy).
"""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.stats import t


PROJECT = Path(__file__).resolve().parents[2]
SOURCE = PROJECT/'task/geoand/outputs/anchor_seed5_arena_helvetica_20261019'
OUT = PROJECT/'task/geoand/outputs/anchor_seed5_compromise_20261019'


def read(name):
    with (SOURCE/name).open() as handle:
        return list(csv.DictReader(handle))


def write(name, rows):
    with (OUT/name).open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    geometry = {r['policy']:r for r in read('geometry_points.csv')}
    downstream, seeds = read('downstream_points.csv'), read('downstream_validation_seeds.csv')
    assert len(geometry) == 13 and len(downstream) == 52 and len(seeds) == 260
    rows = []
    for policy, geo in geometry.items():
        cases = [r for r in downstream if r['policy'] == policy]
        assert len(cases) == 4 and len({r['dataset'] for r in cases}) == 4
        by_seed = []
        for seed in range(5):
            records = [r for r in seeds if r['policy'] == policy and int(r['seed']) == seed]
            assert len(records) == 4 and len({r['dataset'] for r in records}) == 4
            by_seed.append(float(np.mean([float(r['val_accuracy_pct']) for r in records])))
        mean_accuracy = float(np.mean([float(r['val_accuracy_pct']) for r in cases]))
        np.testing.assert_allclose(np.mean(by_seed), mean_accuracy, rtol=1e-12)
        rows.append(dict(policy=policy, formula=geo['formula'],
                         geometry_mean_anchors=float(geo['mean_anchors']),
                         normalized_validation_dG=float(geo['normalized_validation_dG']),
                         downstream_mean_anchors=float(np.mean([int(r['anchors']) for r in cases])),
                         downstream_macro_accuracy_pct=mean_accuracy,
                         downstream_macro_f1_pct=float(np.mean([float(r['val_macro_f1_pct']) for r in cases])),
                         downstream_position_payload_sum_mib=sum(float(r['positional_mib']) for r in cases)))
    best_geometry = min(r['normalized_validation_dG'] for r in rows)
    best_accuracy = max(r['downstream_macro_accuracy_pct'] for r in rows)
    for r in rows:
        r['geometry_gap_to_best_pct'] = 100*(r['normalized_validation_dG']/best_geometry-1)
        r['accuracy_gap_to_best_pp'] = best_accuracy-r['downstream_macro_accuracy_pct']
    choices = []
    for geometry_tolerance, accuracy_tolerance in [(10,.5),(20,.5),(30,1),(50,1)]:
        eligible = [r for r in rows if r['geometry_gap_to_best_pct'] <= geometry_tolerance
                    and r['accuracy_gap_to_best_pp'] <= accuracy_tolerance]
        assert eligible
        choice = min(eligible, key=lambda r:r['geometry_mean_anchors'])
        down_choice = min(eligible, key=lambda r:r['downstream_mean_anchors'])['policy']
        memory_choice = min(eligible, key=lambda r:r['downstream_position_payload_sum_mib'])['policy']
        if (geometry_tolerance, accuracy_tolerance) == (20, .5):
            assert down_choice == memory_choice == choice['policy']
        choices.append(dict(geometry_tolerance_pct=geometry_tolerance,
                            accuracy_tolerance_pp=accuracy_tolerance,
                            selected_policy=choice['policy'],
                            downstream_anchor_choice=down_choice,
                            downstream_payload_choice=memory_choice,
                            eligible_policies=','.join(r['policy'] for r in eligible)))
    assert choices[1]['selected_policy'] == 'sqrt20'
    selected = next(r for r in rows if r['policy'] == 'sqrt20')
    comparisons = []
    for comparator in ['sqrt15', 'sqrt25', 'power2_3']:
        other = next(r for r in rows if r['policy'] == comparator)
        delta = []
        for seed in range(5):
            mean = lambda p: np.mean([float(r['val_accuracy_pct']) for r in seeds
                                      if r['policy'] == p and int(r['seed']) == seed])
            delta.append(float(mean('sqrt20')-mean(comparator)))
        half = float(t.ppf(.975,4)*np.std(delta,ddof=1)/np.sqrt(5))
        comparisons.append(dict(selected='sqrt20', comparator=comparator,
            geometry_error_change_pct=100*(selected['normalized_validation_dG']/other['normalized_validation_dG']-1),
            geometry_budget_change_pct=100*(selected['geometry_mean_anchors']/other['geometry_mean_anchors']-1),
            downstream_budget_change_pct=100*(selected['downstream_mean_anchors']/other['downstream_mean_anchors']-1),
            validation_accuracy_change_pp=float(np.mean(delta)),
            paired_seed_t95_low_pp=float(np.mean(delta))-half,
            paired_seed_t95_high_pp=float(np.mean(delta))+half))
    details = []
    for row in downstream:
        if row['policy'] == 'sqrt20':
            dataset_best = max(float(r['val_accuracy_pct']) for r in downstream if r['dataset'] == row['dataset'])
            details.append(dict(dataset=row['dataset'], nodes=int(row['nodes']), anchors=int(row['anchors']),
                                 val_accuracy_pct=float(row['val_accuracy_pct']),
                                 val_accuracy_sd_pp=float(row['val_accuracy_sd_pp']),
                                 accuracy_gap_to_dataset_best_pp=dataset_best-float(row['val_accuracy_pct'])))
    write('all_rules.csv', rows)
    write('tolerance_sensitivity.csv', choices)
    write('paired_validation_comparisons.csv', comparisons)
    write('selected_dataset_counts.csv', details)
    (OUT/'selection.json').write_text(json.dumps(dict(selected='sqrt20',
        formula='min(N, ceil(20*sqrt(N)))', uses_test=False, preference_analysis_is_posthoc=True,
        geometry_tolerance_pct=20, downstream_macro_accuracy_tolerance_pp=.5,
        rationale='Smallest budget meeting both practical validation tolerances',
        costs_are_anchor_counts_not_measured_runtime=True,
        uncertainty='Five paired seed differences; unadjusted exploratory t intervals, no equivalence claim'), indent=2)+'\n')
    notes = ['# 五 seed 锚点规则的折中选择','',
        '推荐统一默认规则：min(N, ceil(20*sqrt(N)))。',
        '此建议同时考虑几何恢复和四数据集等权下游验证 Accuracy，预算按锚点数衡量。',
        '选择尺度：几何验证误差距扫描最优不超过 20%，下游宏平均验证 Accuracy 距最优不超过 0.5 pp。',
        '这是检查结果后的实用偏好，不是实验预声明阈值、显著性阈值或普遍最优结论。',
        '满足该条件的规则为 sqrt20/sqrt25/sqrt30；sqrt20 的几何/下游平均锚点预算及下游 N*m 载荷都最小。','',
        '与 sqrt25 相比，sqrt20 少约 20% 锚点，几何误差高约 6.51%，下游平均验证 Accuracy 低 0.321 pp。',
        '该 Accuracy 配对差值的五 seed t(4) 区间为约 [-0.977, 0.335] pp；不能证明等效或认定精度可靠下降。',
        '与 sqrt15 相比，sqrt20 多约 33.3% 锚点，几何误差降低 8.77%，下游 Accuracy 高 0.258 pp。',
        'N^(2/3) 更节省预算，但其几何归一化验证误差比 sqrt20 高约 60.4%，不适合兼顾两类任务。','',
        'sqrt20 并非各数据集都最佳：Cora 的验证 Accuracy SD=3.270 pp，大于 sqrt25 的 1.157 pp；',
        'Photo 的均值低于该数据集最好规则 1.333 pp。逐图差距见 selected_dataset_counts.csv。',
        '若只偏好下游分类或更在意 Cora 稳定性，可偏向 sqrt25；若允许更大几何误差以省预算，sqrt15 也合理。','',
        '不能据锚点数量比例推断训练耗时或峰值显存同比下降；预处理共享缓存，不是严格端到端成本对照。',
        '所有选择只使用验证指标；没有用测试结果改变推荐。','']
    (OUT/'README.md').write_text('\n'.join(notes))
    sources = [SOURCE/name for name in ['geometry_points.csv','downstream_points.csv','downstream_validation_seeds.csv']]
    sources.append(Path(__file__).resolve())
    (OUT/'provenance.json').write_text(json.dumps({str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},indent=2)+'\n')
    print(json.dumps(dict(selected=selected, comparisons=comparisons, details=details,
                         preference_sensitivity=choices), indent=2))


if __name__ == '__main__':
    main()
