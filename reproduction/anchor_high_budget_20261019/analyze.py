"""Audit and merge old five-seed results with near-N budgets; render all rules."""
import argparse
import csv
import hashlib
import importlib.util
import json
from pathlib import Path
import zipfile

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.backends.backend_pdf import PdfPages
from PIL import Image

HERE=Path(__file__).resolve().parent
PROJECT=HERE.parents[1]
spec=importlib.util.spec_from_file_location('high_rules',HERE/'budget_rules.py')
rules=importlib.util.module_from_spec(spec);spec.loader.exec_module(rules)
STYLE=PROJECT/'reproduction/anchor_arena13_20261019/render.py'
spec=importlib.util.spec_from_file_location('high_arena_style',STYLE)
style=importlib.util.module_from_spec(spec);spec.loader.exec_module(style)
OUT=PROJECT/'task/geoand/outputs/anchor_high_budget_comparison_20261019'
SOURCES=set()

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def read(path):SOURCES.add(path);return json.loads(path.read_text())
def csv_write(path,rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def paths(task):
    base=PROJECT/('task/geoand/outputs' if task=='geometry' else 'task/downstream_task/outputs')
    return base/f'anchor_seed5_{task}_20261019',base/f'anchor_high_budget_{task}_20261019'

def collect(task):
    old,new=paths(task);old_status=read(old/'status.json');new_status=read(new/'status.json')
    assert old_status['status']==new_status['status']=='complete'
    configs={name:read(folder/'config.json') for name,folder in [('old',old),('new',new)]}
    maintenance=new/'storage_maintenance.json'
    if maintenance.exists():read(maintenance)
    storage=new/'lossless_checkpoint_storage.json'
    if storage.exists():
        storage_report=read(storage)
        for path,item in storage_report['checkpoints'].items():
            assert item['all_tensors_bit_identical'] and sha(path)==item['stored_sha256']
    storage=new/'lossless_json_storage.json'
    if storage.exists():
        storage_report=read(storage)
        for path,item in storage_report['files'].items():
            assert item['parsed_data_equal'] and sha(path)==item['stored_sha256']
    old_audit=read(old/'fresh_and_reference_audit.json');assert old_audit['passed']
    rows=[];cases={};unique_new=set();aliases=0
    for ref in read(old/'result_provenance.json'):
        path=Path(ref['path']);assert sha(path)==ref['sha256']
        r=read(path);assert r['policy'] in rules.OLD_POLICIES
        rows.append(dict(result=r,requested_policy=r['policy'],source_result=str(path),
            record_kind='previous_five_seed_fit',alias_metadata='',canonical_policy=r['policy']))
        cases[r['dataset'],r.get('graph',''),r['seed']]=r
    for (dataset,graph,seed),reference in sorted(cases.items()):
        group=new/dataset/f'seed{seed}'
        if task=='geometry':group/=graph
        for policy in rules.NEW_POLICIES:
            dest=group/policy
            aliaspath=dest/'alias.json'
            if aliaspath.exists():
                alias=read(aliaspath)
                assert alias['experiment_id']==configs['new']['experiment_id'] and alias['policy']==policy
                path=Path(alias['canonical_result']);assert sha(path)==alias['canonical_result_sha256']
                aliases+=1;kind='equivalent_budget_alias'
            else:path=dest/'result.json';kind='new_fit'
            r=read(path)
            assert r['experiment_id']==configs['new']['experiment_id']
            assert (r['dataset'],r.get('graph',''),r['seed'])==(dataset,graph,seed)
            n=r['nodes'];m=r['anchors'] if task=='geometry' else r['landmarks']
            assert m==rules.count_for(policy,n) and m==rules.count_for(r['policy'],n)
            assert r['graph_sha256']==reference['graph_sha256']
            if task=='geometry':
                assert r['epochs']==100 and r['split_sha256']==reference['split_sha256']
                assert r['coordinates_sha256']==reference['coordinates_sha256']
            else:assert r['details']['epochs']==400 and not r['original_attributes_used']
            audit=read(path.parent/'audit.json');assert audit['passed']
            assert sha(path.parent/'model.pt')==audit['checkpoint_sha256']
            payload='predictions.npz' if task=='geometry' else 'embeddings.npz'
            assert sha(path.parent/payload)==audit['predictions_sha256' if task=='geometry' else 'embedding_sha256']
            rows.append(dict(result=r,requested_policy=policy,source_result=str(path),record_kind=kind,
                alias_metadata=str(aliaspath) if kind=='equivalent_budget_alias' else '',canonical_policy=r['policy']))
            unique_new.add(str(path))
    assert len(unique_new)==new_status['fresh_fits'] and aliases==new_status['equivalent_aliases']
    expected=2100 if task=='geometry' else 420
    assert len(rows)==expected
    keys=[(r['result']['dataset'],r['result'].get('graph',''),r['requested_policy'],r['result']['seed']) for r in rows]
    assert len(set(keys))==expected
    return rows,dict(task=task,logical_results=expected,new_fits=len(unique_new),aliases=aliases)

def geometry_data(records):
    conditions=sorted({(r['result']['dataset'],r['result']['graph']) for r in records});assert len(conditions)==20
    summary=[];raw=[]
    for dataset,graph in conditions:
        for policy in rules.POLICIES:
            batch=[r for r in records if (r['result']['dataset'],r['result']['graph'],r['requested_policy'])==(dataset,graph,policy)]
            assert sorted(r['result']['seed'] for r in batch)==list(range(5))
            values=[r['result']['val_dG'] for r in batch]
            n=batch[0]['result']['nodes'];m=rules.count_for(policy,n)
            summary.append(dict(dataset=dataset,graph=graph,policy=policy,nodes=n,anchors=m,seeds=5,
                val_dG_mean=float(np.mean(values)),val_dG_std=float(np.std(values,ddof=1)),
                train_dG_mean=float(np.mean([r['result']['train_dG'] for r in batch])),
                train_dG_std=float(np.std([r['result']['train_dG'] for r in batch],ddof=1))))
            for record in batch:
                r=record['result']
                raw.append(dict(dataset=dataset,graph=graph,policy=policy,seed=r['seed'],nodes=n,anchors=m,
                    train_dG=r['train_dG'],val_dG=r['val_dG'],training_seconds=r['training_seconds'],
                    parameters=r['parameters'],peak_cuda_allocated_bytes=r['peak_cuda_allocated_bytes'],
                    fit_evaluate_save_audit_seconds=r.get('fit_evaluate_save_audit_seconds'),
                    source_result=record['source_result'],record_kind=record['record_kind'],
                    canonical_policy=record['canonical_policy'],alias_metadata=record['alias_metadata']))
    # Hold the original 13-rule reference fixed: previous points keep their y values.
    reference={key:float(np.exp(np.mean([np.log(r['val_dG_mean']) for r in summary
        if (r['dataset'],r['graph'])==key and r['policy'] in rules.OLD_POLICIES]))) for key in conditions}
    points=[]
    for policy in rules.POLICIES:
        batch=[r for r in summary if r['policy']==policy]
        value=float(np.exp(np.mean([np.log(r['val_dG_mean']/reference[r['dataset'],r['graph']]) for r in batch])))
        points.append(dict(policy=policy,formula=rules.LABELS[policy],mean_anchors=float(np.mean([r['anchors'] for r in batch])),
            normalized_validation_dG=value,anchors_min=min(r['anchors'] for r in batch),
            anchors_max=max(r['anchors'] for r in batch),
            mean_anchor_fraction=float(np.mean([r['anchors']/r['nodes'] for r in batch])),
            seeds=5,conditions=20))
    return points,summary,raw

def downstream_data(records):
    summary=[];raw=[]
    for dataset in style.DATASETS:
        for policy in rules.POLICIES:
            batch=[r for r in records if r['result']['dataset']==dataset and r['requested_policy']==policy]
            assert sorted(r['result']['seed'] for r in batch)==list(range(5))
            n=batch[0]['result']['nodes'];m=rules.count_for(policy,n)
            item=dict(dataset=dataset,policy=policy,formula=rules.LABELS[policy],nodes=n,anchors=m,anchor_fraction=m/n,seeds=5)
            for metric in ['accuracy','macro_f1']:
                for split in ['val','test']:
                    values=[r['result']['probes']['tuned'][split][metric]*100 for r in batch]
                    item[split+'_'+metric+'_pct']=float(np.mean(values))
                    item[split+'_'+metric+'_sd_pp']=float(np.std(values,ddof=1))
            item['standalone_new_fits']=sum(r['record_kind']=='new_fit' for r in batch)
            item['equivalent_aliases']=sum(r['record_kind']=='equivalent_budget_alias' for r in batch)
            summary.append(item)
            for record in batch:
                r=record['result']
                raw.append(dict(dataset=dataset,policy=policy,seed=r['seed'],nodes=n,anchors=m,
                    val_accuracy_pct=100*r['probes']['tuned']['val']['accuracy'],
                    val_macro_f1_pct=100*r['probes']['tuned']['val']['macro_f1'],
                    training_seconds=r['details']['training_seconds'],
                    parameters=r['details']['trainable_parameters'],
                    peak_cuda_allocated_bytes=r['details']['peak_cuda_allocated_bytes'],
                    anchor_preprocessing_seconds=r['positions']['preprocessing_seconds'],
                    full_fit_seconds=r.get('preprocess_train_probe_save_audit_seconds'),
                    source_result=record['source_result'],record_kind=record['record_kind'],
                    canonical_policy=record['canonical_policy'],alias_metadata=record['alias_metadata']))
    macro=[]
    for policy in rules.POLICIES:
        batch=[r for r in summary if r['policy']==policy]
        macro.append(dict(policy=policy,formula=rules.LABELS[policy],mean_anchors=float(np.mean([r['anchors'] for r in batch])),
            val_accuracy_pct=float(np.mean([r['val_accuracy_pct'] for r in batch])),
            val_macro_f1_pct=float(np.mean([r['val_macro_f1_pct'] for r in batch]))))
    return summary,macro,raw

def boundary_comparisons(geometry,conditions,details,macro):
    rows=[]
    for dataset in style.DATASETS:
        group=[r for r in details if r['dataset']==dataset]
        old_best=max((r for r in group if r['policy'] in rules.OLD_POLICIES),key=lambda r:r['val_accuracy_pct'])
        new_best=max(group,key=lambda r:r['val_accuracy_pct'])
        full=next(r for r in group if r['policy']=='power1_1')
        rows.append(dict(task='downstream',condition=dataset,
            original_best_policy=old_best['policy'],original_best_metric=old_best['val_accuracy_pct'],
            expanded_best_policy=new_best['policy'],expanded_best_metric=new_best['val_accuracy_pct'],
            all_nodes_metric=full['val_accuracy_pct'],metric='validation_accuracy_pct',
            expanded_best_change_vs_original=new_best['val_accuracy_pct']-old_best['val_accuracy_pct'],
            all_nodes_change_vs_original=full['val_accuracy_pct']-old_best['val_accuracy_pct'],change_unit='percentage_points'))
    old_best=max((r for r in macro if r['policy'] in rules.OLD_POLICIES),key=lambda r:r['val_accuracy_pct'])
    new_best=max(macro,key=lambda r:r['val_accuracy_pct']);full=next(r for r in macro if r['policy']=='power1_1')
    rows.append(dict(task='downstream',condition='equal_dataset_macro',original_best_policy=old_best['policy'],
        original_best_metric=old_best['val_accuracy_pct'],expanded_best_policy=new_best['policy'],
        expanded_best_metric=new_best['val_accuracy_pct'],all_nodes_metric=full['val_accuracy_pct'],metric='validation_accuracy_pct',
        expanded_best_change_vs_original=new_best['val_accuracy_pct']-old_best['val_accuracy_pct'],
        all_nodes_change_vs_original=full['val_accuracy_pct']-old_best['val_accuracy_pct'],change_unit='percentage_points'))
    if geometry:
        old_best=min((r for r in geometry if r['policy'] in rules.OLD_POLICIES),key=lambda r:r['normalized_validation_dG'])
        new_best=min(geometry,key=lambda r:r['normalized_validation_dG']);full=next(r for r in geometry if r['policy']=='power1_1')
        rows.append(dict(task='geometry',condition='equal_condition_geomean',original_best_policy=old_best['policy'],
            original_best_metric=old_best['normalized_validation_dG'],expanded_best_policy=new_best['policy'],
            expanded_best_metric=new_best['normalized_validation_dG'],all_nodes_metric=full['normalized_validation_dG'],
            metric='normalized_validation_dG',expanded_best_change_vs_original=100*(new_best['normalized_validation_dG']/old_best['normalized_validation_dG']-1),
            all_nodes_change_vs_original=100*(full['normalized_validation_dG']/old_best['normalized_validation_dG']-1),change_unit='relative_percent'))
    return rows

def diagnostics(out,details,downraw,geometry=None,conditions=None,georaw=None):
    """Describe paired seed changes and resources without significance claims."""
    paired=[]
    for dataset in style.DATASETS:
        group=[r for r in details if r['dataset']==dataset]
        original=max((r for r in group if r['policy'] in rules.OLD_POLICIES),key=lambda r:r['val_accuracy_pct'])
        expanded=max(group,key=lambda r:r['val_accuracy_pct'])
        for comparison,policy in [('expanded_best_vs_original_best',expanded['policy']),
                                  ('all_nodes_vs_original_best','power1_1')]:
            baseline={r['seed']:r['val_accuracy_pct'] for r in downraw
                      if r['dataset']==dataset and r['policy']==original['policy']}
            candidate={r['seed']:r['val_accuracy_pct'] for r in downraw
                       if r['dataset']==dataset and r['policy']==policy}
            changes=np.array([candidate[s]-baseline[s] for s in range(5)])
            paired.append(dict(dataset=dataset,comparison=comparison,baseline_policy=original['policy'],
                candidate_policy=policy,paired_seeds=5,mean_change_pp=float(changes.mean()),
                change_sd_pp=float(changes.std(ddof=1)),minimum_change_pp=float(changes.min()),
                maximum_change_pp=float(changes.max()),wins=int(np.sum(changes>1e-10)),
                ties=int(np.sum(np.abs(changes)<=1e-10)),losses=int(np.sum(changes < -1e-10))))
    csv_write(out/'downstream_paired_boundary.csv',paired)
    resources=[]
    for task,raw in [('geometry',georaw or []),('downstream',downraw)]:
        keys=sorted({(r['dataset'],r.get('graph',''),r['policy']) for r in raw})
        for dataset,graph,policy in keys:
            batch=[r for r in raw if (r['dataset'],r.get('graph',''),r['policy'])==(dataset,graph,policy)]
            assert len(batch)==5 and len({r['source_result'] for r in batch})==5
            n,m=batch[0]['nodes'],batch[0]['anchors']
            row=dict(task=task,dataset=dataset,graph=graph,policy=policy,nodes=n,anchors=m,
                anchor_fraction=m/n,seeds=5,alias_records=sum(r['record_kind']=='equivalent_budget_alias' for r in batch),
                parameters_mean=float(np.mean([r['parameters'] for r in batch])),
                float32_position_matrix_mib=4*n*m/2**20,
                training_seconds_median=float(np.median([r['training_seconds'] for r in batch])),
                peak_cuda_allocated_mib_median=float(np.median([r['peak_cuda_allocated_bytes']/2**20 for r in batch])),
                anchor_preprocessing_seconds_median=(float(np.median([r['anchor_preprocessing_seconds'] for r in batch]))
                    if task=='downstream' else None))
            resources.append(row)
    csv_write(out/'resource_summary.csv',resources)
    if geometry:
        original=min((r for r in geometry if r['policy'] in rules.OLD_POLICIES),key=lambda r:r['normalized_validation_dG'])
        expanded=min(geometry,key=lambda r:r['normalized_validation_dG'])
        comparison=[]
        for dataset,graph in sorted({(r['dataset'],r['graph']) for r in conditions}):
            group={r['policy']:r for r in conditions if (r['dataset'],r['graph'])==(dataset,graph)}
            for name,policy in [('expanded_best_vs_original_best',expanded['policy']),('all_nodes_vs_original_best','power1_1')]:
                a,b=group[original['policy']],group[policy]
                comparison.append(dict(dataset=dataset,graph=graph,comparison=name,
                    baseline_policy=original['policy'],candidate_policy=policy,
                    baseline_val_dG_mean=a['val_dG_mean'],candidate_val_dG_mean=b['val_dG_mean'],
                    relative_change_percent=100*(b['val_dG_mean']/a['val_dG_mean']-1)))
        csv_write(out/'geometry_boundary_conditions.csv',comparison)

def findings(out,comparisons,details,geometry):
    lines=['# 扩展至全节点后的结果','',
        '所有数值均来自 seed 0–4 的验证结果；测试集不参与规则选择。',
        '新增八条规则后共比较 21 条。以下“最佳”指本次扫描的验证均值最高，并非统计上已确立的最优。','',
        '## 下游任务','',
        '| 数据集 | 原最佳规则 | 原验证 Accuracy | 扩展后最佳规则 | 扩展后验证 Accuracy | 全节点 N |',
        '|---|---|---:|---|---:|---:|']
    for row in comparisons:
        if row['task']!='downstream' or row['condition']=='equal_dataset_macro':continue
        group={r['policy']:r for r in details if r['dataset']==row['condition']}
        def value(policy):
            r=group[policy];return f"{r['val_accuracy_pct']:.3f} ± {r['val_accuracy_sd_pp']:.3f}%"
        lines.append(f"| {row['condition']} | {rules.LABELS[row['original_best_policy']]} | "
            f"{value(row['original_best_policy'])} | {rules.LABELS[row['expanded_best_policy']]} | "
            f"{value(row['expanded_best_policy'])} | {value('power1_1')} |")
    macro=next(r for r in comparisons if r['condition']=='equal_dataset_macro')
    lines+=['',f"要求四数据集使用同一规则、再对数据集等权平均时：原扫描最佳统一规则 "
        f"{rules.LABELS[macro['original_best_policy']]} 为 {macro['original_best_metric']:.3f}%，"
        f"扩展后最佳统一规则 {rules.LABELS[macro['expanded_best_policy']]} 为 {macro['expanded_best_metric']:.3f}%"
        f"（+{macro['expanded_best_change_vs_original']:.3f} 个百分点）；"
        f"全节点 {macro['all_nodes_metric']:.3f}%。该等权平均只用于汇总，四个数据集仍分别作图。",'',
        '高预算并不保证更高的验证均值。seed 配对差值见 downstream_paired_boundary.csv；'
        '增加扫描规则后的最佳均值有选择偏差，不能仅凭误差棒或均值升降声称显著改善或过拟合。']
    if geometry:
        r=next(r for r in comparisons if r['task']=='geometry')
        lines+=['','## 几何恢复','',
            f"原扫描最佳为 {rules.LABELS[r['original_best_policy']]}，归一化验证 dG={r['original_best_metric']:.6f}；"
            f"扩展后最佳为 {rules.LABELS[r['expanded_best_policy']]}，dG={r['expanded_best_metric']:.6f}"
            f"（相对变化 {r['expanded_best_change_vs_original']:+.2f}%）；全节点 dG={r['all_nodes_metric']:.6f}"
            f"（相对原最佳 {r['all_nodes_change_vs_original']:+.2f}%）。dG 越低越好。",'',
            '聚合先取各条件的五 seed 均值，再作 20 个数据集/构图条件的等权几何平均。'
            '各条件的变化另见 geometry_boundary_conditions.csv，不能将平均改善理解为每种网络都改善。']
        middle=next(p for p in geometry if p['policy']=='sqrt40')
        best=min(geometry,key=lambda p:p['normalized_validation_dG'])
        lines+=['','## 一个预算折中候选','',
            f"如果希望几何与下游共用一条新增候选规则，可考虑 ceil(40√N)，数量封顶 N。"
            f"其几何汇总验证误差比原扫描最佳低 "
            f"{100*(1-middle['normalized_validation_dG']/r['original_best_metric']):.2f}%，"
            f"平均锚点数比本次几何最佳少 {100*(1-middle['mean_anchors']/best['mean_anchors']):.2f}%；"
            f"相应地，几何误差比本次最佳高 {100*(middle['normalized_validation_dG']/best['normalized_validation_dG']-1):.2f}%。"
            '它也是四数据集统一规则的下游验证均值最佳点，但下游增益很小。'
            '这是偏向节约预算的候选，未确立唯一拐点，也不替代按任务选择规则。']
    lines+=['','## 成本与解释边界','',
        '位置矩阵为 N×m，float32 理论大小为 4Nm 字节；32 维输入投影的权重增加量为 32Δm。'
        'm=N 时位置矩阵为 N×N，因此节点数继续扩大时，全节点预算的存储和预处理成本会迅速增长。',
        '新增下游批次中，PubMed 的 40√N 与 N 分别使用 5617 和 19717 个锚点。'
        '具体阶段时间、参数量与显存见 resource_summary.csv。GPU 共享程度、并发及分配状态会影响测量，'
        '尤其不能将旧批次与新批次的训练秒数差解释为预算本身带来的加速。',
        '几何实验每个图/seed 的全节点距离仅在 RAM 中预处理一次，各预算取相同排列的列前缀；'
        '共享预处理时间不能重复计入每一规则，也不能当作各预算独立预处理的计时。',
        '锚点仍为均匀无放回随机选择，训练期间固定；全节点只是所有节点的图距离特征，'
        '不额外提供真实坐标或分类标签。增大 m 同时改变参数量和初始化随机流，这不是固定参数量的因果消融。','']
    (out/'RESULTS.md').write_text('\n'.join(lines))

def plot_points(rows,geometry):
    if geometry:return rows
    groups={}
    for row in rows:groups.setdefault(row['anchors'],[]).append(row)
    result=[]
    for group in groups.values():
        for r in group:np.testing.assert_allclose([r['val_accuracy_pct'],r['val_accuracy_sd_pp']],
            [group[0]['val_accuracy_pct'],group[0]['val_accuracy_sd_pp']],rtol=1e-12)
        primary=next((r for r in group if r['policy']=='power1_1'),group[0])
        item=dict(primary,equivalent_rules=','.join(r['policy'] for r in group))
        if len(group)>1:
            style.FORMULAS[item['policy']]='\n'.join(BASE_FORMULAS[r['policy']] for r in group)
        result.append(item)
    return result

NEW_COLORS=['#8C564B','#9467BD','#BCBD22','#1F77B4','#FF7F0E','#2CA02C','#D62728','#525252']
BASE_FORMULAS=dict(style.FORMULAS)
for policy in rules.NEW_POLICIES:
    BASE_FORMULAS[policy]=(r'$\lceil '+policy[4:]+r'\sqrt{N}\rceil$') if policy.startswith('sqrt') else (
        r'$N$' if policy=='power1_1' else r'$\lceil N^{'+policy[5:].replace('_','/')+r'}\rceil$')

def plots(geometry,downstream,out,geometry_metric="normalized_validation_dG",geometry_xscale="log"):
    font_manager.fontManager.addfont(str(style.TEXT_FONT))
    plt.rcParams.update({'font.family':'Helvetica Neue','font.size':12,'font.weight':'normal',
        'font.style':'normal','mathtext.fontset':'cm','pdf.fonttype':42,'svg.fonttype':'path'})
    style.COLORS.update(dict(zip(rules.NEW_POLICIES,NEW_COLORS)))
    qa=[]
    with PdfPages(out/'all_arena_figures.pdf') as pdf:
        cases=([('geometry',geometry,True)] if geometry else [])+[(d,[r for r in downstream if r['dataset']==d],False) for d in style.DATASETS]
        for name,rows,is_geo in cases:
            style.FORMULAS=dict(BASE_FORMULAS)
            data=plot_points(rows,is_geo);style.POLICIES=tuple(r['policy'] for r in data)
            fig,panel=style.chart(name,data,is_geo,out,logical_rule_count=21,geometry_metric=geometry_metric,
                                  geometry_xscale=geometry_xscale)
            pdf.savefig(fig,facecolor=style.BG);plt.close(fig);qa.append(panel)
    image=Image.new('RGB',(2240,1520),style.BG)
    for i,dataset in enumerate(style.DATASETS):
        with Image.open(out/f'{dataset}_arena.png') as f:
            tile=f.convert('RGB');tile.thumbnail((1120,760),Image.Resampling.LANCZOS)
            image.paste(tile,((i%2)*1120,(i//2)*760))
    image.save(out/'downstream_preview.png')
    return qa

def verify_previous_points(geometry,downstream):
    previous=PROJECT/'task/geoand/outputs/anchor_seed5_arena_helvetica_20261019'
    path=previous/'downstream_points.csv';SOURCES.add(path)
    with path.open() as f:old={(r['dataset'],r['policy']):r for r in csv.DictReader(f)}
    for r in downstream:
        if r['policy'] in rules.OLD_POLICIES:
            before=old[r['dataset'],r['policy']]
            for metric in ['anchors','val_accuracy_pct','val_accuracy_sd_pp']:
                np.testing.assert_allclose(r[metric],float(before[metric]),rtol=1e-12,atol=1e-12)
    if geometry:
        path=previous/'geometry_points.csv';SOURCES.add(path)
        with path.open() as f:old={r['policy']:r for r in csv.DictReader(f)}
        for r in geometry:
            if r['policy'] in rules.OLD_POLICIES:
                for metric in ['mean_anchors','normalized_validation_dG']:
                    np.testing.assert_allclose(r[metric],float(old[r['policy']][metric]),rtol=1e-12,atol=1e-12)

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--downstream-only',action='store_true');parser.add_argument('--out',type=Path,default=OUT)
    args=parser.parse_args();out=args.out.resolve();out.mkdir(parents=True,exist_ok=True)
    down,audit_down=collect('downstream');details,macro,downraw=downstream_data(down)
    geometry=None;audit_geometry=None
    if not args.downstream_only:
        geo,audit_geometry=collect('geometry');geometry,conditions,georaw=geometry_data(geo)
        csv_write(out/'geometry_points.csv',geometry);csv_write(out/'geometry_conditions.csv',conditions)
        csv_write(out/'geometry_validation_seeds.csv',georaw)
        new=paths('geometry')[1];preprocessing=[]
        def preprocessing_row(path,record,attempt):
            return dict(dataset=path.parent.parent.parent.name,seed=int(path.parent.parent.name[4:]),
                graph=path.parent.name,attempt=attempt,anchors=record['anchors'],
                preprocessing_seconds=record['preprocessing_seconds'],position_sha256=record['position_sha256'],
                prefix_verified_columns=record['prefix_exactly_verified_columns'],storage=record['storage'])
        for path in sorted(new.glob('*/seed*/*/shared_preprocessing.json')):
            preprocessing.append(preprocessing_row(path,read(path),'last_saved_attempt'))
        prior=new/'preprocessing_before_storage_retry.json'
        if prior.exists():
            for path,item in read(prior)['records'].items():
                preprocessing.append(preprocessing_row(Path(path),item['record'],'before_storage_retry'))
        assert sum(r['attempt']=='last_saved_attempt' for r in preprocessing)==100
        csv_write(out/'geometry_shared_preprocessing.csv',preprocessing)
    csv_write(out/'downstream_points.csv',details);csv_write(out/'downstream_macro.csv',macro)
    csv_write(out/'downstream_validation_seeds.csv',downraw)
    comparisons=boundary_comparisons(geometry,conditions if geometry else None,details,macro)
    csv_write(out/'boundary_comparisons.csv',comparisons)
    # Physical time sums must count each canonical fit once, never its aliases.
    unique={}
    for task,rows in [('geometry',georaw if geometry else []),('downstream',downraw)]:
        for r in rows:
            unique.setdefault(r['source_result'],dict(task=task,source_result=r['source_result'],
                dataset=r['dataset'],seed=r['seed'],anchors=r['anchors'],
                actual_fitted_policy=r['canonical_policy'],training_seconds=r['training_seconds'],
                parameters=r['parameters'],peak_cuda_allocated_bytes=r['peak_cuda_allocated_bytes']))
    csv_write(out/'unique_fit_resources.csv',list(unique.values()))
    diagnostics(out,details,downraw,geometry,conditions if geometry else None,georaw if geometry else None)
    findings(out,comparisons,details,geometry)
    verify_previous_points(geometry,details)
    qa=plots(geometry,details,out)
    choice=dict(uses_test=False,downstream_best_accuracy=max(macro,key=lambda r:r['val_accuracy_pct']),
        downstream_best_macro_f1=max(macro,key=lambda r:r['val_macro_f1_pct']))
    if geometry:choice['geometry_best']=min(geometry,key=lambda r:r['normalized_validation_dG'])
    (out/'selection.json').write_text(json.dumps(choice,indent=2)+'\n')
    notes=['# 扩展至 N 的锚点预算实验','',
        '21 条数量规则、每个条件五个 seed。新增 40/50/60/70√N、N^0.95、N^0.98、N^0.99 与全节点 N。',
        '新增规则沿用随机无放回单节点锚点、原图/划分/模型/优化器/100 或 400 轮训练。',
        '当截断到 N 导致数量相同，同图同 seed 的规则共享同一实际训练，显式 alias 引用；不会伪造额外独立重复。',
        '各下游图将等价预算合并为一个点、同一标签框列出对应规则；标题同时给出规则数与实际预算数。','',
        '几何归一化固定使用原十三条规则的五-seed条件均值几何平均作为参照，使旧点纵坐标可直接与此前版本比较。',
        '所有21条规则共享同一条件参照，前沿按21规则验证均值重新计算；不以测试分数筛选。',
        'N 个锚点仍仅提供图最短路特征，不提供锚点真实坐标或节点标签。','',
        'Cora/CiteSeer/PubMed/Photo 分图，点为五 seed 验证 Accuracy 均值，误差棒为样本标准差。',
        'Helvetica Neue Regular、纯黑 Regular 标题、Computer Modern 数学、递增对数横轴、无底部小字。','',
        '## 下游四数据集等权验证结果','',
        '| 规则 | 平均锚点数 | 验证 Accuracy (%) | 验证 Macro-F1 (%) |','|---|---:|---:|---:|']
    for r in sorted(macro,key=lambda r:r['mean_anchors']):notes.append(f"| {r['formula']} | {r['mean_anchors']:.1f} | {r['val_accuracy_pct']:.3f} | {r['val_macro_f1_pct']:.3f} |")
    if geometry:
        notes+=['','## 几何恢复验证结果','','| 规则 | 平均锚点数 | 归一化验证 dG |','|---|---:|---:|']
        for r in sorted(geometry,key=lambda r:r['mean_anchors']):notes.append(f"| {r['formula']} | {r['mean_anchors']:.1f} | {r['normalized_validation_dG']:.6f} |")
    notes+=['','原始 13 规则与新增规则的完整 source_result、别名、阶段计时均保留在逐 seed CSV。',
        '全节点边界、扩展最优与原扫描最优的量化比较见 boundary_comparisons.csv。',
        'downstream_paired_boundary.csv 提供同 seed 的验证差值、样本标准差及胜/平/负次数；规则由同一验证集选出，这些描述不能当作选择后显著性检验。',
        'resource_summary.csv 汇总每条规则的阶段时间、参数量、峰值显存和理论 float32 位置矩阵大小；重复预算明确标记，耗时总和只计 unique_fit_resources.csv 的实际训练。',
        'geometry_shared_preprocessing.csv 单列按图/seed 共享的距离预处理，包括已保存的磁盘保护恢复前记录；在写出记录前中断的工作不在阶段计时总和内，因此它仍不是完整墙钟时长。',
        'CPU/GPU 并发与共享距离预处理使时间记录不等价于独占 GPU 速度比较。五 seed 与固定划分也不足以确立普遍最优规则。',
        '为节省磁盘，部分新增模型的 ZIP 容器采用无损 DEFLATE 存储；替换前独立加载并逐张量检查 bit-identical，记录原/新 SHA256。新增 JSON 去除缩进空白并验证解析值完全相同，刷新别名引用哈希。模型参数、结果数值与原13规则文件不变。',
        '增加锚点数同时增加输入投影参数并改变初始化随机流；这不是同参数量因果消融。',
        '如果最高预算仍改善，只能说明本扫描范围未饱和；若某些点退步，也不能仅凭均值认定统计显著过拟合。','']
    (out/'README.md').write_text('\n'.join(notes))
    SOURCES.update([Path(__file__).resolve(),HERE/'budget_rules.py',HERE/'compact_checkpoints.py',STYLE,style.SKILL/'scripts/render.py',style.TEXT_FONT])
    (out/'provenance.json').write_text(json.dumps({str(p):sha(p) for p in sorted(SOURCES)},indent=2)+'\n')
    (out/'qa.json').write_text(json.dumps(dict(downstream=audit_down,geometry=audit_geometry,
        panels=qa,visual_inspection='pending',validation_only_selection=True,
        previous_thirteen_rule_coordinates_unchanged=True),indent=2)+'\n')
    bundle=out/'anchor_high_budget_21rules.zip'
    with zipfile.ZipFile(bundle,'w',compression=zipfile.ZIP_DEFLATED) as z:
        for path in sorted(out.iterdir()):
            if path.is_file() and path!=bundle:z.write(path,arcname='anchor_high_budget_21rules/'+path.name)
    print(json.dumps(choice,indent=2));print(out)

if __name__=='__main__':main()
