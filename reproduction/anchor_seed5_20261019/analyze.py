"""Audit five-seed summaries, compare paired candidates, and redraw clean plots."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

import common as shared
import numpy as np
from scipy.stats import t
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

sys.path.insert(0,str(shared.PROJECT/'reproduction/anchor_power13_20261019'))
import render_clean_en as clean

DOWN=shared.PROJECT/'task/downstream_task/outputs/anchor_seed5_downstream_20261019'
GEOM=shared.PROJECT/'task/geoand/outputs/anchor_seed5_geometry_20261019'
OLD=shared.PROJECT/'task/geoand/outputs/anchor_power13_comparison_20261019'
OUT=shared.PROJECT/'task/geoand/outputs/anchor_seed5_comparison_20261019'


def read(path):
    with Path(path).open() as f:return list(csv.DictReader(f))


def ci(values):
    values=np.asarray(values,dtype=float);assert len(values)==5 and np.isfinite(values).all()
    mean=float(values.mean());sd=float(values.std(ddof=1));half=float(t.ppf(.975,4)*sd/np.sqrt(5))
    return dict(mean=mean,sd=sd,ci95_low=mean-half,ci95_high=mean+half,n=5)


def downstream():
    status=json.loads((DOWN/'status.json').read_text());assert status['status']=='complete'
    assert status['fresh_fits']==104 and status['reused_fits']==156 and status['total_fits']==260
    assert json.loads((DOWN/'fresh_and_reference_audit.json').read_text())['passed']
    summary=[r for r in read(DOWN/'summary.csv') if r['protocol']=='tuned']
    raw=[r for r in read(DOWN/'all_metrics.csv') if r['protocol']=='tuned']
    assert len(summary)==52 and len(raw)==260
    old={(r['dataset'],r['policy']):r for r in read(OLD/'downstream_dataset_points.csv')}
    details=[];points=[]
    for policy in shared.POLICIES:
        cases=[]
        for dataset in shared.DATASETS:
            row=next(r for r in summary if r['dataset']==dataset and r['policy']==policy)
            records=[r for r in raw if r['dataset']==dataset and r['policy']==policy]
            assert sorted(int(r['seed']) for r in records)==shared.ALL_SEEDS and int(row['n'])==5
            reference=old[(dataset,policy)]
            item=dict(policy=policy,dataset=dataset,nodes=int(reference['nodes']),anchors=int(row['anchors']),n=5)
            for metric in ['val_accuracy','val_macro_f1','test_accuracy','test_macro_f1']:
                values=np.array([float(r[metric]) for r in records])
                np.testing.assert_allclose(values.mean(),float(row[metric+'_mean']),rtol=1e-12)
                np.testing.assert_allclose(values.std(ddof=1),float(row[metric+'_std']),rtol=1e-12)
                item[metric+'_pct']=100*float(row[metric+'_mean'])
                item[metric+'_sd_pp']=100*float(row[metric+'_std'])
            details.append(item);cases.append(item)
        point=dict(policy=policy,label=shared.rules.LABELS[policy],n=5,
            mean_anchors=float(np.mean([r['anchors'] for r in cases])),
            total_positional_mib=sum(4*r['nodes']*r['anchors']/2**20 for r in cases))
        for metric in ['val_accuracy','val_macro_f1','test_accuracy','test_macro_f1']:
            point[metric+'_pct']=float(np.mean([r[metric+'_pct'] for r in cases]))
        points.append(point)
    pairs=[]
    for dataset in shared.DATASETS+['Four-dataset mean']:
        for metric in ['val_accuracy','val_macro_f1','test_accuracy','test_macro_f1']:
            values=[]
            for seed in shared.ALL_SEEDS:
                datasets=shared.DATASETS if dataset=='Four-dataset mean' else [dataset]
                delta=[]
                for name in datasets:
                    lookup={r['policy']:r for r in raw if r['dataset']==name and int(r['seed'])==seed}
                    delta.append(100*(float(lookup['power2_3'][metric])-float(lookup['sqrt20'][metric])))
                values.append(float(np.mean(delta)))
            pairs.append(dict(dataset=dataset,metric=metric,comparison='power2_3_minus_sqrt20',**ci(values)))
    shared.write_csv(OUT/'downstream_dataset_points.csv',details)
    shared.write_csv(OUT/'downstream_points.csv',points)
    shared.write_csv(OUT/'paired_downstream_differences.csv',pairs)
    old_points={r['policy']:r for r in read(OLD/'downstream_points.csv')}
    change=[]
    for row in points:
        item=dict(policy=row['policy'])
        for metric in ['val_accuracy_pct','val_macro_f1_pct','test_accuracy_pct','test_macro_f1_pct']:
            item[metric+'_3seeds']=float(old_points[row['policy']][metric]);item[metric+'_5seeds']=row[metric]
            item[metric+'_change_pp']=row[metric]-float(old_points[row['policy']][metric])
        change.append(item)
    shared.write_csv(OUT/'three_vs_five_seeds.csv',change)
    return points,details,pairs


def geometry():
    status=json.loads((GEOM/'status.json').read_text());assert status['status']=='complete'
    assert status['fresh_fits']==520 and status['reused_fits']==780 and status['total_fits']==1300
    assert json.loads((GEOM/'fresh_and_reference_audit.json').read_text())['passed']
    rows=read(GEOM/'validation_summary.csv');assert len(rows)==260 and all(int(r['n'])==5 for r in rows)
    conditions=sorted({(r['dataset'],r['graph']) for r in rows});assert len(conditions)==20
    base={c:float(np.exp(np.mean([np.log(float(r['val_dG_mean'])) for r in rows if (r['dataset'],r['graph'])==c]))) for c in conditions}
    points=[]
    for policy in shared.POLICIES:
        rr=[r for r in rows if r['policy']==policy]
        points.append(dict(policy=policy,label=shared.rules.LABELS[policy],n=5,
            mean_anchors=float(np.mean([int(r['anchors']) for r in rr])),
            relative_validation_dG=float(np.exp(np.mean([np.log(float(r['val_dG_mean'])/base[(r['dataset'],r['graph'])]) for r in rr])))))
    expected={r['policy']:r['relative_validation_geomean'] for r in json.loads((GEOM/'selection.json').read_text())['ranking']}
    for r in points:np.testing.assert_allclose(r['relative_validation_dG'],expected[r['policy']],rtol=1e-12)
    runs=json.loads((GEOM/'all_runs.json').read_text());assert len(runs)==1300
    paired=[];all_seed_logs={seed:[] for seed in shared.ALL_SEEDS}
    for dataset,tag in conditions:
        differences=[]
        for seed in shared.ALL_SEEDS:
            rr={r['policy']:r for r in runs if r['dataset']==dataset and r['graph']==tag and r['seed']==seed}
            value=float(np.log(rr['power2_3']['val_dG']/rr['sqrt20']['val_dG']))
            differences.append(value);all_seed_logs[seed].append(value)
        stats=ci(differences)
        paired.append(dict(dataset=dataset,graph=tag,n=5,ratio=float(np.exp(stats['mean'])),
            ci95_low=float(np.exp(stats['ci95_low'])),ci95_high=float(np.exp(stats['ci95_high']))))
    stats=ci([np.mean(all_seed_logs[seed]) for seed in shared.ALL_SEEDS])
    paired.append(dict(dataset='All conditions',graph='equal weight',n=5,ratio=float(np.exp(stats['mean'])),
        ci95_low=float(np.exp(stats['ci95_low'])),ci95_high=float(np.exp(stats['ci95_high']))))
    shared.write_csv(OUT/'geometry_points.csv',points)
    shared.write_csv(OUT/'paired_geometry_ratios.csv',paired)
    return points,paired


def save(fig,name):
    for ext in ['png','pdf','svg']:fig.savefig(OUT/f'{name}.{ext}',dpi=220,facecolor=clean.BG)
    plt.close(fig)


def plots(points,details,geo,pairs,geo_pairs):
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'text.color':clean.INK,
        'axes.labelcolor':clean.INK,'pdf.fonttype':42,'svg.fonttype':'path','axes.unicode_minus':False})
    specs=[]
    if geo:specs.append(('geometry_pareto',geo,'mean_anchors','relative_validation_dG','Geometry | 10 datasets, 2 graphs | 5 seeds',True))
    for dataset in shared.DATASETS:
        rr=[r for r in details if r['dataset']==dataset]
        specs.append((dataset+'_pareto',rr,'anchors','val_accuracy_pct',f"{dataset} | N = {rr[0]['nodes']:,} | 5 seeds, mean ± SD",False))
    with PdfPages(OUT/'all_pareto_figures.pdf') as pdf:
        for name,rows,cost,metric,config,is_geo in specs:
            fig=clean.build(rows,cost,metric,config,is_geo)
            for ext in ['png','pdf','svg']:fig.savefig(OUT/f'{name}.{ext}',dpi=220,facecolor=clean.BG)
            pdf.savefig(fig,facecolor=clean.BG);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(12,5.1),facecolor=clean.BG)
    fig.subplots_adjust(left=.16,right=.97,bottom=.19,top=.82,wspace=.22)
    fig.text(.16,.92,r'$\lceil N^{2/3}\rceil-\lceil20\sqrt{N}\rceil$ | 5 paired seeds | 95% t CI',fontsize=12)
    for ax,metric,label in zip(axes,['val_accuracy','test_accuracy'],['Validation accuracy difference (pp)','Test accuracy difference (pp)']):
        rr=[r for r in pairs if r['metric']==metric]
        ax.set_facecolor(clean.BG);ax.axvline(0,color='#9CA49D',linewidth=1)
        for i,r in enumerate(rr):
            ax.errorbar(r['mean'],i,xerr=[[r['mean']-r['ci95_low']],[r['ci95_high']-r['mean']]],fmt='o',
                color=clean.COLORS['power2_3'],elinewidth=1.25,capsize=4,markersize=5)
        ax.set_yticks(range(len(rr)),[r['dataset'] for r in rr] if ax is axes[0] else ['']*len(rr));ax.invert_yaxis()
        ax.set_xlabel(label,fontsize=10);ax.spines[['top','right']].set_visible(False)
        ax.grid(axis='x',color='#E0E1DA',linestyle=':',linewidth=.65);ax.set_axisbelow(True)
    save(fig,'paired_downstream')
    if geo_pairs:
        fig,ax=plt.subplots(figsize=(9,10),facecolor=clean.BG);fig.subplots_adjust(left=.25,right=.95,bottom=.1,top=.91)
        ax.set_facecolor(clean.BG);ax.set_title('Geometry | 5 paired seeds | 95% t CI',loc='left',fontsize=12,pad=16)
        ax.axvline(1,color='#9CA49D',linewidth=1);ax.set_xscale('log')
        for i,r in enumerate(geo_pairs):
            ax.errorbar(r['ratio'],i,xerr=[[r['ratio']-r['ci95_low']],[r['ci95_high']-r['ratio']]],fmt='o',
                color=clean.COLORS['power2_3'],elinewidth=1.1,capsize=3,markersize=4)
        labels=[r['dataset'] if r['dataset']=='All conditions' else r['dataset']+' / '+r['graph'] for r in geo_pairs]
        ax.set_yticks(range(len(labels)),labels,fontsize=9);ax.invert_yaxis()
        lo=min(r['ci95_low'] for r in geo_pairs)*.85;hi=max(r['ci95_high'] for r in geo_pairs)*1.2
        ax.set_xlim(lo,hi)
        ax.xaxis.set_major_locator(FixedLocator([v for v in [.25,.5,1,2,3,5,10,20] if lo<=v<=hi]))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda value,pos:f'{value:g}'))
        ax.xaxis.set_minor_locator(NullLocator())
        ax.set_xlabel(r'Validation dG ratio (log scale): $\lceil N^{2/3}\rceil / \lceil20\sqrt{N}\rceil$',fontsize=11)
        ax.spines[['top','right']].set_visible(False);ax.grid(axis='x',color='#E0E1DA',linestyle=':',linewidth=.65);ax.set_axisbelow(True)
        save(fig,'paired_geometry')


def report(points,details,geo,pairs,geo_pairs):
    lines=['# GeoAnD 锚点数量规则：五 seed 复核','',
        '范围：全部十三种平方根/幂律规则，各数据集 seed 0、1、2、3、4。原 seed 0–2 经审计复用，只新训练 3、4。',
        '下游新增 104 次、复用 156 次，合计 260 次；几何恢复'+('新增 520 次、复用 780 次，合计 1300 次有效训练结果。' if geo else '仍在运行，本版仅报告已完成的下游。'),
        '节点划分、随机无放回选点、模型、损失、优化器和训练轮数均保持原协议。下游固定原标签划分；几何恢复沿用原 seed 对数据/图、节点划分、锚点和训练初始化的作用。','',
        '## 下游四数据集等权平均','',
        '| 规则 | 平均锚点数 | 验证 Accuracy (%) | 验证 Macro-F1 (%) | 测试 Accuracy (%) | 测试 Macro-F1 (%) |',
        '|---|---:|---:|---:|---:|---:|']
    for r in sorted(points,key=lambda r:r['mean_anchors']):
        lines.append(f"| {r['label']} | {r['mean_anchors']:.2f} | {r['val_accuracy_pct']:.4f} | {r['val_macro_f1_pct']:.4f} | {r['test_accuracy_pct']:.4f} | {r['test_macro_f1_pct']:.4f} |")
    lines+=['','## 每个数据集测试 Accuracy','',
        '| 规则 | '+' | '.join(shared.DATASETS)+' |','|---|'+'---:|'*4]
    for policy in shared.POLICIES:
        rows={r['dataset']:r for r in details if r['policy']==policy}
        lines.append('| '+shared.rules.LABELS[policy]+' | '+' | '.join(f"{rows[d]['test_accuracy_pct']:.2f} ± {rows[d]['test_accuracy_sd_pp']:.2f}" for d in shared.DATASETS)+' |')
    lines+=['','数值为五 seed 均值 ± 样本标准差。原三 seed 与新五 seed 共享 seed 0–2，不能把两份汇总当成独立样本检验；three_vs_five_seeds.csv 仅作描述性变化记录。','',
        '## 重点候选的配对差值','',
        '下表为 N^(2/3) 减 20√N 的 Accuracy 差值，单位百分点；每个 seed 先配对，再对五个差值计算均值和 t(4) 95% 区间。','',
        '| 数据集 | 验证均值差 | 验证 95% CI | 测试均值差 | 测试 95% CI |','|---|---:|---|---:|---|']
    for dataset in shared.DATASETS+['Four-dataset mean']:
        a=next(r for r in pairs if r['dataset']==dataset and r['metric']=='val_accuracy')
        b=next(r for r in pairs if r['dataset']==dataset and r['metric']=='test_accuracy')
        lines.append(f"| {dataset} | {a['mean']:+.3f} | [{a['ci95_low']:+.3f}, {a['ci95_high']:+.3f}] | {b['mean']:+.3f} | [{b['ci95_low']:+.3f}, {b['ci95_high']:+.3f}] |")
    if geo:
        lines+=['','## 几何恢复','',
            '仍以每个图条件十三种规则的五 seed 平均误差几何均值作参照，再对二十个有效条件取几何平均；不使用固定数量基准。','',
            '| 规则 | 平均锚点数 | 归一化验证 dG |','|---|---:|---:|']
        for r in sorted(geo,key=lambda r:r['mean_anchors']):lines.append(f"| {r['label']} | {r['mean_anchors']:.2f} | {r['relative_validation_dG']:.6f} |")
        ratio=geo_pairs[-1]
        lines+=['',f"配对几何平均验证误差比 N^(2/3)/20√N = {ratio['ratio']:.4f}，95% t 区间 [{ratio['ci95_low']:.4f}, {ratio['ci95_high']:.4f}]。",
            '该区间先在每个 seed 内等权汇总二十个条件的 log 误差比，再对五个 seed 作 t 区间；不是把一百个图-seed 组合当作独立样本。',
            '配对误差比与“先求各条件五 seed 算术均值再作几何聚合”的主表估计量不同，二者均明确保留，不混用。']
        if (GEOM/'selected_test.json').exists():
            test=json.loads((GEOM/'selected_test.json').read_text());assert test['test_used_to_select'] is False
            lines+=['',f"几何恢复另在验证选择完成后评估最佳验证规则及预先指定的 N^(2/3)、20√N：{GEOM/'selected_test_summary.csv'}。测试分数不用于重新选择规则，也未用验证节点重新训练。"]
    lines+=['','## 核验与解释限制','',
        '- 所有记录恰好包含 seed 0–4，无重复计数；新旧权重形状、图与划分、锚点身份、轮数和保存预测都经过核验。',
        '- 下游全部新旧表示均重跑探针及预测；几何恢复重算保存预测的训练/验证 dG。',
        '- 新几何图输入采用无损压缩保存，保留精确边、坐标、特征与划分；可重建的距离矩阵不重复落盘。完整模型、预测和训练历史保留。',
        '- 为腾出空间，对本会话生成的旧 positions.pt 缓存做 ZIP 无损压缩，逐文件验证张量值与 SHA256 不变；未删除模型或数值结果。压缩前后文件哈希见 reproduction/anchor_seed5_20261019/cache_compaction.json。',
        '- 五个 seed 仍然很少。配对 t 区间依赖 seed 差值近似正态的假设，只描述当前图/划分/seed 协议；不代表对新数据集的泛化区间。',
        '- 本次候选与重点比较来自先前三 seed 结果，是探索性复核；没有进行多重比较校正，不能据此宣称普遍最优或因果缩放律。',
        '- 图中前沿只根据五 seed 验证均值计算，测试集仅报告；均值前沿不等于统计显著性。','']
    (OUT/('REPORT.md' if geo else 'DOWNSTREAM_REPORT.md')).write_text('\n'.join(lines))


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--downstream-only',action='store_true');args=parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    points,details,pairs=downstream();geo=None;geo_pairs=None
    if not args.downstream_only:geo,geo_pairs=geometry()
    plots(points,details,geo,pairs,geo_pairs);report(points,details,geo,pairs,geo_pairs)
    source_files=[DOWN/f for f in ['config.json','summary.csv','all_metrics.csv','fresh_and_reference_audit.json','result_provenance.json']]
    if geo:source_files += [GEOM/f for f in ['config.json','validation_summary.csv','all_runs.json','selection.json','fresh_and_reference_audit.json','result_provenance.json']]
    if geo and (GEOM/'runtime_resume.json').exists():source_files.append(GEOM/'runtime_resume.json')
    if geo and (GEOM/'selected_test.json').exists():source_files.append(GEOM/'selected_test.json')
    source_files += [Path(__file__),Path(clean.__file__),shared.HERE/'PLAN.md',shared.HERE/'cache_compaction.json',shared.HERE/'chart_contract.json']
    shared.write_json(OUT/'provenance.json',{str(p):shared.sha(p) for p in source_files})
    shared.write_json(OUT/'qa.json',dict(n=5,all_seed_ids=[0,1,2,3,4],downstream_seed_replay=True,
        geometry_ranking_replay=bool(geo),original_and_new_seeds_audited=True,panels=clean.QA,visual_inspection='pending'))
    shared.write_json(OUT/'analysis.json',dict(status='complete' if geo else 'downstream_complete_geometry_pending',
        seeds=[0,1,2,3,4],new_downstream_fits=104,new_geometry_fits=520 if geo else None,
        combined_downstream_fits=260,combined_geometry_fits=1300 if geo else None,uses_test_to_select=False))
    shared.write_json(OUT/'chart_contract.json',json.loads((shared.HERE/'chart_contract.json').read_text()))
    print(json.dumps(dict(output=str(OUT),downstream_best_validation=max(points,key=lambda r:r['val_accuracy_pct']),
        geometry_best_validation=min(geo,key=lambda r:r['relative_validation_dG']) if geo else None),ensure_ascii=False,indent=2))


if __name__=='__main__':main()
