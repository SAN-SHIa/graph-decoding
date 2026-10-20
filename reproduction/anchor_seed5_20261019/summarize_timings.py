"""Summarize recorded timing components; never infer end-to-end wall duration."""
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path
import sys

import numpy as np


PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT/'task/downstream_task/anchor_ratio'))
from budget_rules import SQRT_POWER_POLICIES, LABELS

GEOM = PROJECT/'task/geoand/outputs/anchor_seed5_geometry_20261019'
DOWN = PROJECT/'task/downstream_task/outputs/anchor_seed5_downstream_20261019'
OUT = PROJECT/'task/geoand/outputs/anchor_seed5_timing_20261019'
SOURCES = set()


def read(path):
    SOURCES.add(path)
    return json.loads(path.read_text())


def write(name, rows):
    with (OUT/name).open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def records(folder, task, count):
    status = read(folder/'status.json')
    assert status['status'] == 'complete' and status['total_fits'] == count
    result = []
    for ref in read(folder/'result_provenance.json'):
        path = Path(ref['path'])
        assert hashlib.sha256(path.read_bytes()).hexdigest() == ref['sha256']
        r = read(path)
        training = float(r['training_seconds'] if task == 'geometry' else r['details']['training_seconds'])
        preprocessing = None if task == 'geometry' else float(r['positions']['preprocessing_seconds'])
        assert np.isfinite(training) and training > 0
        assert preprocessing is None or (np.isfinite(preprocessing) and preprocessing >= 0)
        old = r['seed'] < 3
        assert ref['reused'] == old and r['seed'] in range(5)
        result.append(dict(task=task, dataset=r['dataset'], graph=r.get('graph',''),
            policy=r['policy'], formula=LABELS[r['policy']], seed=r['seed'], nodes=r['nodes'],
            anchors=r['anchors'] if task=='geometry' else r['landmarks'],
            epochs=r['epochs'] if task=='geometry' else r['details']['epochs'],
            batch='original_seeds_0_2' if old else 'extension_seeds_3_4',
            device=r['device'], worker_pid=r['worker_pid'], training_seconds=training,
            anchor_preprocessing_seconds=preprocessing,
            training_plus_anchor_preprocessing_seconds=None if preprocessing is None else training+preprocessing,
            source_result=str(path)))
        if task == 'downstream' and 'representation_seconds' in r:
            np.testing.assert_allclose(r['representation_seconds'], training+preprocessing, rtol=1e-12)
    assert len(result) == count
    return result


def summarize(rows, keys):
    groups = defaultdict(list)
    for r in rows:
        groups[tuple(r[k] for k in keys)].append(r)
    output = []
    for values, group in sorted(groups.items()):
        item = dict(zip(keys, values))
        item.update(runs=len(group), seeds=','.join(map(str,sorted({r['seed'] for r in group}))))
        for metric in ['training_seconds', 'anchor_preprocessing_seconds', 'training_plus_anchor_preprocessing_seconds']:
            vals = [r[metric] for r in group if r[metric] is not None]
            item[metric+'_available_runs'] = len(vals)
            for stat, value in [('sum',sum(vals)), ('mean',np.mean(vals) if vals else None),
                                ('median',np.median(vals) if vals else None),
                                ('sample_std',np.std(vals,ddof=1) if len(vals)>1 else None),
                                ('min',min(vals) if vals else None), ('max',max(vals) if vals else None)]:
                item[metric+'_'+stat] = None if not vals or value is None else float(value)
        output.append(item)
    return output


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    geometry, downstream = records(GEOM,'geometry',1300), records(DOWN,'downstream',260)
    raw = geometry+downstream
    keyfields = ['task','dataset','graph','policy','seed']
    assert len({tuple(r[k] for k in keyfields) for r in raw}) == 1560
    groups = defaultdict(list)
    for r in raw:
        groups[tuple(r[k] for k in keyfields[:-1])].append(r['seed'])
    assert all(sorted(v)==[0,1,2,3,4] for v in groups.values())
    summary = summarize(raw,['task','policy'])
    write('all_runs_timing.csv',raw)
    write('by_rule.csv',summary)
    write('by_dataset_graph_rule.csv',summarize(raw,['task','dataset','graph','policy']))
    write('by_batch_device_rule.csv',summarize(raw,['task','batch','device','policy']))
    # Geometry shortest-path preprocessing is once per graph/seed at the maximum
    # budget, shared across all thirteen rules. Export it separately, never allocate
    # its measured duration as though it were thirteen independent measurements.
    shared = []
    for task,dataset,graph,seed in sorted({(r['task'],r['dataset'],r['graph'],r['seed']) for r in geometry}):
        sample = next(r for r in geometry if (r['dataset'],r['graph'],r['seed'])==(dataset,graph,seed))
        path = Path(sample['source_result']).parents[1]/'anchors.json'
        meta = read(path)
        shared.append(dict(dataset=dataset,graph=graph,seed=seed,
                           maximum_cached_anchors=len(meta['landmark_nodes']),
                           shared_anchor_preprocessing_seconds=meta.get('preprocessing_seconds'),
                           source_metadata=str(path),cost_allocation='shared_across_13_rules'))
    assert len(shared)==100
    write('geometry_shared_preprocessing.csv',shared)
    lookup = {(r['task'],r['policy']):r for r in summary}
    compact = []
    lines = ['# 五 seed 的已记录耗时','',
        '已核验 1300 个几何结果和 260 个下游结果。每个规则包含几何 20 条件×5 seed=100 次，下游 4 数据集×5 seed=20 次。','',
        '| 规则 | 几何训练累计 (min) | 下游锚点预处理+训练累计 (min) | 几何单次训练均值 (s) | 下游单次预处理+训练均值 (s) |',
        '|---|---:|---:|---:|---:|']
    for policy in SQRT_POWER_POLICIES:
        g,d=lookup['geometry',policy],lookup['downstream',policy]
        assert g['runs']==100 and d['runs']==20
        row=dict(policy=policy,formula=LABELS[policy],
                 geometry_training_sum_minutes=g['training_seconds_sum']/60,
                 downstream_training_sum_minutes=d['training_seconds_sum']/60,
                 downstream_anchor_preprocessing_sum_minutes=d['anchor_preprocessing_seconds_sum']/60,
                 downstream_preprocessing_plus_training_sum_minutes=d['training_plus_anchor_preprocessing_seconds_sum']/60,
                 geometry_training_mean_seconds=g['training_seconds_mean'],
                 downstream_training_mean_seconds=d['training_seconds_mean'],
                 downstream_preprocessing_mean_seconds=d['anchor_preprocessing_seconds_mean'],
                 downstream_preprocessing_plus_training_mean_seconds=d['training_plus_anchor_preprocessing_seconds_mean'])
        compact.append(row)
        lines.append(f"| {row['formula']} | {row['geometry_training_sum_minutes']:.2f} | {row['downstream_preprocessing_plus_training_sum_minutes']:.2f} | {row['geometry_training_mean_seconds']:.2f} | {row['downstream_preprocessing_plus_training_mean_seconds']:.2f} |")
    write('rule_timing_minutes.csv',compact)
    lines += ['',
        '上述累计值是各次已记录耗时相加，不是实际等待/墙钟时长，也不是独占 GPU 算力秒。任务曾并行执行并共享 GPU。',
        '不同规则训练计时不单调，不能将这些记录当成独立、同资源条件的速度基准。by_batch_device_rule.csv 保留原三 seed/新增两 seed 与设备分层。','',
        '计时口径：',
        '- 几何 training_seconds：100 轮训练循环墙钟计时，含训练循环中的标量记录及共享资源等待，前后有 CUDA 同步。模型初始化、数据传输、锚点/图预处理、最终重建/验证评分、保存和审计不含在内。',
        '- 下游 details.training_seconds：400 轮边 BCE 训练及末轮表示导出，回调探针/保存时间通过 paused 扣除。模型初始化、输入搬运等位于开始计时之前。',
        '- 下游 positions.preprocessing_seconds：锚点采样、邻接矩阵与图最短路、log/zscore 标准化和位置特征哈希。各规则独立记录。',
        '- 下游 training+anchor_preprocessing 是上述两项之和，不含读图/结构特征生成、线性探针、保存和核验。不能称完整端到端耗时。',
        '- 几何最大预算锚点距离特征在同一图/seed 上供十三个规则复用，不能按规则独立还原预处理时间。共享记录另见 geometry_shared_preprocessing.csv。','',
        '本表纳入五 seed 的原始训练记录各一次；seed 0–2 在扩展实验中复用，不代表扩展时又耗费一次训练。',
        '完整端到端运行时长缺少独立计时字段，不能从结果文件修改时间或训练耗时总和准确重建。','',
        '逐规则、逐数据集/构图、逐批次/GPU 的均值、中位数、样本标准差、范围及累计值均在 CSV 中；单位见列名。','']
    (OUT/'README.md').write_text('\n'.join(lines))
    SOURCES.update([Path(__file__).resolve(),PROJECT/'task/geoand/experiments/anchor_sensitivity/run.py',
                    PROJECT/'task/downstream_task/edge_bce_tuning/core.py',PROJECT/'task/downstream_task/models/improvements.py'])
    (OUT/'provenance.json').write_text(json.dumps({str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(SOURCES)},indent=2)+'\n')
    print(json.dumps(compact,indent=2))
    print(f'Output: {OUT}')


if __name__=='__main__':
    main()
