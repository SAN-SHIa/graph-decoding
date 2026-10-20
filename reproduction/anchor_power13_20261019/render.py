"""Audit and plot fresh square-root/power-law experiments without fixed baselines."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.text import Text
from matplotlib.transforms import Bbox
import numpy as np

PROJECT=Path(__file__).resolve().parents[2]
HERE=Path(__file__).resolve().parent
DOWN=PROJECT/'task/downstream_task/outputs/anchor_power13_downstream_20261019'
GEOM=PROJECT/'task/geoand/outputs/anchor_power13_geometry_20261019'
OLD=PROJECT/'task/downstream_task/outputs/anchor_rules8_rerun_20261015'
OUT=PROJECT/'task/geoand/outputs/anchor_power13_comparison_20261019'
sys.path.insert(0,str(PROJECT/'task/downstream_task/anchor_ratio'))
from budget_rules import SQRT_POWER_POLICIES as POLICIES, LABELS, count_for

DATASETS=['Cora','CiteSeer','PubMed','Photo']
BLUE,GREY,INK='#2563A6','#929AA3','#25313D'
PLOT_LABELS={p:(r'$\sqrt{N}$' if p=='sqrt1' else '$'+p[4:]+r'\sqrt{N}$')
             if p.startswith('sqrt') else '$N^{'+p[5:].replace('_','/')+'}$' for p in POLICIES}
LABEL_QA=[]


def read_csv(path):
    with path.open() as f:return list(csv.DictReader(f))


def write_csv(name,rows):
    with (OUT/name).open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)


def write_json(name,data):
    (OUT/name).write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n')


def front(rows,cost,metric,maximize=True):
    sign=1 if maximize else -1
    return sorted([r for r in rows if not any(q[cost]<=r[cost] and sign*q[metric]>=sign*r[metric]
        and (q[cost]<r[cost] or sign*q[metric]>sign*r[metric]) for q in rows)],key=lambda r:r[cost])


def place_labels(ax,rows,cost,metric,fontsize=10):
    fig=ax.figure;fig.canvas.draw();renderer=fig.canvas.get_renderer()
    bounds=ax.get_window_extent(renderer).expanded(.99,.98)
    point_boxes=[]
    for row in rows:
        x,y=ax.transData.transform((row[cost],row[metric]));point_boxes.append(Bbox.from_bounds(x-5,y-5,10,10))
    occupied=[]
    offsets=[(8,8),(8,-13),(-8,8),(-8,-13),(18,22),(-18,22),(18,-25),(-18,-25),
             (32,8),(-32,8),(32,-13),(-32,-13),(12,37),(-12,37),(12,-39),(-12,-39),
             (48,20),(-48,20),(48,-24),(-48,-24)]
    for row in sorted(rows,key=lambda r:r[cost]):
        annotation=ax.annotate(PLOT_LABELS[row['policy']],(row[cost],row[metric]),xytext=offsets[0],
            textcoords='offset points',fontsize=fontsize,color=INK,zorder=8,
            arrowprops=dict(arrowstyle='-',color='#ADB3B9',linewidth=.65,shrinkA=2,shrinkB=5))
        choices=[]
        for dx,dy in offsets:
            annotation.set_position((dx,dy));annotation.set_ha('left' if dx>=0 else 'right')
            annotation.set_va('bottom' if dy>=0 else 'top')
            annotation.update_positions(renderer)
            box=Text.get_window_extent(annotation,renderer=renderer).expanded(1.08,1.16)
            overlap=sum((i.width*i.height if (i:=Bbox.intersection(box,b)) is not None else 0) for b in occupied)
            obstruction=sum((i.width*i.height if (i:=Bbox.intersection(box,b)) is not None else 0) for b in point_boxes)
            visible=Bbox.intersection(box,bounds)
            outside=box.width*box.height-(visible.width*visible.height if visible is not None else 0)
            score=10*overlap+3*obstruction+30*outside+.1*(dx*dx+dy*dy)**.5
            choices.append((score,dx,dy,box))
        _,dx,dy,box=min(choices,key=lambda r:r[0])
        annotation.set_position((dx,dy));annotation.set_ha('left' if dx>=0 else 'right')
        annotation.set_va('bottom' if dy>=0 else 'top');occupied.append(box)
    overlaps=0
    for i,a in enumerate(occupied):
        for b in occupied[i+1:]:
            box=Bbox.intersection(a,b)
            if box is not None and box.width*box.height>10:overlaps+=1
    LABEL_QA.append(dict(panel=ax.get_title(loc='left'),label_count=len(rows),overlaps=overlaps))


def draw(ax,rows,cost,metric,maximize=True,sd=None):
    frontier=front(rows,cost,metric,maximize);keys={r['policy'] for r in frontier}
    ax.plot([r[cost] for r in frontier],[r[metric] for r in frontier],color=BLUE,linewidth=1.5,zorder=2)
    for row in rows:
        yes=row['policy'] in keys;color=BLUE if yes else GREY
        if sd:ax.errorbar(row[cost],row[metric],yerr=row[sd],fmt='none',ecolor=color,alpha=.4,linewidth=.8,capsize=2,zorder=1)
        ax.scatter(row[cost],row[metric],marker='o' if yes else 'x',color=color,s=37,linewidth=1.1,zorder=4)
    best=(max if maximize else min)(rows,key=lambda r:r[metric])
    ax.scatter(best[cost],best[metric],marker='*',s=110,color=BLUE,edgecolor='white',linewidth=.6,zorder=5)
    ax.spines[['top','right']].set_visible(False)
    ax.spines[['left','bottom']].set_color('#B9BEC4');ax.grid(color='#E7E9EC',linewidth=.65);ax.set_axisbelow(True)
    ax.tick_params(labelsize=9)
    miny=min(r[metric]-(r[sd] if sd else 0) for r in rows)
    maxy=max(r[metric]+(r[sd] if sd else 0) for r in rows)
    margin=max((maxy-miny)*.18,.08)
    ax.set_ylim(miny-margin,maxy+margin)
    ax.set_xlim(0,max(r[cost] for r in rows)*1.18)
    place_labels(ax,rows,cost,metric,9.5 if sd else 10)


def save(fig,name):
    for ext in ['png','pdf','svg']:fig.savefig(OUT/f'{name}.{ext}',dpi=210,facecolor='white')
    plt.close(fig)


def legend(fig,y=.145):
    fig.legend(handles=[Line2D([],[],color=BLUE,marker='o',label='经验帕累托前沿'),
        Line2D([],[],color=GREY,marker='x',linestyle='none',label='被支配'),
        Line2D([],[],color=BLUE,marker='*',linestyle='none',markersize=10,label='最高验证均值')],
        loc='lower center',bbox_to_anchor=(.5,y),ncol=3,frameon=False,fontsize=10)


def header(fig,title,detail):
    fig.text(.055,.95,title,fontsize=18,weight='bold');fig.text(.055,.895,detail,fontsize=10.5)


def footer(fig):
    fig.text(.055,.085,'标签省略取整符号：所有规则均向上取整并截断到 N。只按验证集判定前沿；连线不代表未测预算已被验证。',fontsize=9.5,color='#66717C')
    fig.text(.055,.038,'成本为锚点数量或单份 float32 距离矩阵规模，非实测运行时间。3 seed 不支持显著性或通用最优公式结论。',fontsize=9.5,color='#66717C')


def downstream_data():
    status=json.loads((DOWN/'status.json').read_text());assert status['status']=='complete' and status['fresh_fits']==156
    assert json.loads((DOWN/'fresh_audit.json').read_text())['passed']
    config=json.loads((DOWN/'config.json').read_text());assert config['policies']==list(POLICIES)
    raw=[r for r in read_csv(DOWN/'all_metrics.csv') if r['protocol']=='tuned' and r['method'].startswith('geoand_')]
    assert len(raw)==156 and all(r['reused_reference']=='False' for r in raw)
    summary={(r['method'][7:],r['dataset']):r for r in read_csv(DOWN/'summary.csv')
        if r['protocol']=='tuned' and r['method'].startswith('geoand_')}
    resources={(r['policy'],r['dataset']):r for r in read_csv(DOWN/'resource_summary.csv')}
    nodes={d:json.loads((DOWN/d/'seed0/dataset.json').read_text())['nodes'] for d in DATASETS}
    details=[];aggregates=[]
    for policy in POLICIES:
        rr=[]
        for dataset in DATASETS:
            r=summary[(policy,dataset)];m=count_for(policy,nodes[dataset]);resource=resources[(policy,dataset)]
            assert m==int(resource['anchors'])
            vals=[r for r in raw if r['method']=='geoand_'+policy and r['dataset']==dataset]
            assert sorted(int(r['seed']) for r in vals)==[0,1,2]
            row=dict(policy=policy,label=LABELS[policy],dataset=dataset,nodes=nodes[dataset],anchors=m,n_seeds=3,
                positional_mib=4*m*nodes[dataset]/2**20,parameters=int(resource['parameters']))
            for metric in ['val_accuracy','val_macro_f1','test_accuracy','test_macro_f1']:
                x=np.array([float(x[metric]) for x in vals]);np.testing.assert_allclose(x.mean(),float(r[metric+'_mean']),rtol=1e-12)
                np.testing.assert_allclose(x.std(ddof=1),float(r[metric+'_std']),rtol=1e-12)
                row[metric+'_pct']=100*x.mean();row[metric+'_sd_pp']=100*x.std(ddof=1)
            details.append(row);rr.append(row)
        aggregate=dict(policy=policy,label=LABELS[policy],n_datasets=4,n_seeds=3,
            mean_anchors=float(np.mean([r['anchors'] for r in rr])),total_positional_mib=sum(r['positional_mib'] for r in rr))
        for metric in ['val_accuracy','val_macro_f1','test_accuracy','test_macro_f1']:
            aggregate[metric+'_pct']=float(np.mean([r[metric+'_pct'] for r in rr]))
        aggregates.append(aggregate)
    return aggregates,details


def control_audit():
    rows=[]
    for dataset in DATASETS:
        for seed in [0,1,2]:
            a=DOWN/dataset/f'seed{seed}'/'sqrt20';b=OLD/dataset/f'seed{seed}'/'sqrt20'
            with np.load(a/'embeddings.npz') as aa,np.load(b/'embeddings.npz') as bb:
                same=set(aa.files)==set(bb.files) and all(np.array_equal(aa[k],bb[k]) for k in aa.files)
            x=json.loads((a/'result.json').read_text());y=json.loads((b/'result.json').read_text())
            rows.append(dict(dataset=dataset,seed=seed,embeddings_predictions_exact=same,probes_exact=x['probes']==y['probes']))
    result=dict(checked_fits=12,all_exact=all(r['embeddings_predictions_exact'] and r['probes_exact'] for r in rows),results=rows)
    write_json('sqrt20_replay_audit.json',result)
    return result


def geometry_data():
    status=json.loads((GEOM/'status.json').read_text());assert status['status']=='complete' and status['fresh_fits']==780
    assert json.loads((GEOM/'fresh_audit.json').read_text())['passed']
    rows=read_csv(GEOM/'validation_summary.csv');assert len(rows)==260
    conditions={(r['dataset'],r['graph']) for r in rows};assert len(conditions)==20
    base={k:float(np.exp(np.mean([np.log(float(r['val_dG_mean'])) for r in rows if (r['dataset'],r['graph'])==k]))) for k in conditions}
    result=[]
    for policy in POLICIES:
        rr=[r for r in rows if r['policy']==policy];assert len(rr)==20
        result.append(dict(policy=policy,label=LABELS[policy],n_conditions=20,n_seeds=3,
            mean_anchors=float(np.mean([int(r['anchors']) for r in rr])),
            relative_validation_dG=float(np.exp(np.mean([np.log(float(r['val_dG_mean'])/base[(r['dataset'],r['graph'])]) for r in rr])))))
    expected={r['policy']:r['relative_validation_geomean'] for r in json.loads((GEOM/'selection.json').read_text())['ranking']}
    for r in result:np.testing.assert_allclose(r['relative_validation_dG'],expected[r['policy']],rtol=1e-12)
    return result


def tolerance_choices(down,geometry):
    """Validation-only budget choices for several declared practical tolerances."""
    rows=[]
    best=max(r['val_accuracy_pct'] for r in down)
    for cost in ['mean_anchors','total_positional_mib']:
        for tolerance in [0,.1,.25,.5,1,1.5,2,2.5]:
            eligible=[r for r in down if best-r['val_accuracy_pct']<=tolerance+1e-12]
            chosen=min(eligible,key=lambda r:(r[cost],-r['val_accuracy_pct']))
            assert chosen in front(down,cost,'val_accuracy_pct')
            rows.append(dict(task='downstream',cost_name=cost,tolerance=tolerance,tolerance_unit='Accuracy percentage points',
                policy=chosen['policy'],cost=chosen[cost],validation_metric=chosen['val_accuracy_pct'],
                gap_to_best=best-chosen['val_accuracy_pct']))
    if geometry:
        best=min(r['relative_validation_dG'] for r in geometry)
        for tolerance in [0,5,10,20,50]:
            eligible=[r for r in geometry if r['relative_validation_dG']<=best*(1+tolerance/100)+1e-12]
            chosen=min(eligible,key=lambda r:(r['mean_anchors'],r['relative_validation_dG']))
            assert chosen in front(geometry,'mean_anchors','relative_validation_dG',False)
            rows.append(dict(task='geometry',cost_name='mean_anchors',tolerance=tolerance,tolerance_unit='relative error percent above best',
                policy=chosen['policy'],cost=chosen['mean_anchors'],validation_metric=chosen['relative_validation_dG'],
                gap_to_best=100*(chosen['relative_validation_dG']/best-1)))
    write_csv('budget_choices.csv',rows)
    return rows


def plots(down,details,geometry=None):
    fig,axes=plt.subplots(1,2,figsize=(16,7.3));fig.subplots_adjust(left=.075,right=.97,bottom=.25,top=.77,wspace=.23)
    header(fig,'平方根与幂律规则：下游验证表现与锚点预算','4 个数据集等权平均 × 13 种规则 × 3 seed；全部为本批新训练；不指定固定数量基准。')
    for ax,metric,title in zip(axes,['val_accuracy_pct','val_macro_f1_pct'],['验证 Accuracy','验证 Macro-F1']):
        ax.set_title(title,loc='left',fontsize=12,pad=12);draw(ax,down,'mean_anchors',metric)
        ax.set(xlabel='平均实际锚点数',ylabel=title+'（%；越高越好）')
    legend(fig);footer(fig);save(fig,'downstream_pareto')
    fig,axes=plt.subplots(1,2,figsize=(16,7.3));fig.subplots_adjust(left=.075,right=.97,bottom=.25,top=.77,wspace=.23)
    header(fig,'下游验证 Accuracy：两种成本口径','横轴分别为平均锚点数与四图距离特征规模；所有十三种规则同等展示。')
    for ax,cost,title in zip(axes,['mean_anchors','total_positional_mib'],['平均实际锚点数','四图距离特征有效载荷之和（MiB）']):
        ax.set_title(title,loc='left',fontsize=12,pad=12);draw(ax,down,cost,'val_accuracy_pct')
        ax.set(xlabel=title,ylabel='平均验证 Accuracy（%）')
    legend(fig);footer(fig);save(fig,'downstream_cost')
    fig,axes=plt.subplots(2,2,figsize=(16,11));fig.subplots_adjust(left=.075,right=.97,bottom=.16,top=.84,wspace=.23,hspace=.38)
    header(fig,'各下游数据集：平方根与幂律锚点预算','每图全部 13 种规则；点为 3 seed 均值，误差棒为样本标准差；每个面板使用自己的坐标范围。')
    for ax,dataset in zip(axes.flat,DATASETS):
        rr=[r for r in details if r['dataset']==dataset]
        ax.set_title(f"{dataset}  ·  N = {rr[0]['nodes']:,}",loc='left',fontsize=12,pad=12)
        draw(ax,rr,'anchors','val_accuracy_pct',sd='val_accuracy_sd_pp');ax.set(xlabel='实际锚点数',ylabel='验证 Accuracy（%）')
    footer(fig);save(fig,'downstream_by_dataset')
    if geometry:
        fig,axes=plt.subplots(1,2,figsize=(16,7.3));fig.subplots_adjust(left=.075,right=.97,bottom=.25,top=.77,wspace=.23)
        header(fig,'GeoAnD：平方根与幂律锚点预算的帕累托比较','几何恢复：20 个有效条件 × 3 seed；下游：4 个数据集 × 3 seed；两条线均只比较这 13 种规则。')
        axes[0].set_title('几何恢复（左下方向更优）',loc='left',fontsize=12,pad=12)
        draw(axes[0],geometry,'mean_anchors','relative_validation_dG',False)
        axes[0].set(xlabel='平均实际锚点数',ylabel='归一化验证 dG（全部规则几何均值 = 1）')
        axes[1].set_title('下游节点分类（左上方向更优）',loc='left',fontsize=12,pad=12)
        draw(axes[1],down,'mean_anchors','val_accuracy_pct')
        axes[1].set(xlabel='平均实际锚点数',ylabel='平均验证 Accuracy（%）')
        legend(fig);footer(fig);save(fig,'anchor_pareto_overview')


def report(down,details,geometry,choices):
    lines=['# GeoAnD 平方根与幂律锚点数量实验','',
        '所有规则均为随机无放回单节点锚点；仅数量变化，没有多尺度集合。平方根系数 1/5/10/15/20/25/30；幂指数 3/5、2/3、3/4、4/5、5/6、9/10；全部向上取整、截断到 N。','',
        '下游：4 图 × 13 规则 × 3 seed = 156 次新训练，400 epochs、Adam lr=0.004、纯边 BCE、8 维输出；固定标签划分，原始节点属性不参与。',
        '几何恢复：'+('20 个有效图条件 × 13 规则 × 3 seed = 780 次新训练，100 epochs、Adam lr=0.002、约 60/10/30 划分；clusters 两种图不连通，记录为不支持。' if geometry else '仍在运行，本版仅报告已完整完成的下游任务。'),'',
        '## 下游聚合结果','',
        '四图等权平均，单位为百分数；前沿只使用验证集，不根据测试集挑选。','',
        '| 规则 | 平均锚点数 | 验证 Accuracy | 验证 Macro-F1 | 测试 Accuracy | 测试 Macro-F1 |','|---|---:|---:|---:|---:|---:|']
    for r in sorted(down,key=lambda r:r['mean_anchors']):
        lines.append(f"| {r['label']} | {r['mean_anchors']:.2f} | {r['val_accuracy_pct']:.4f} | {r['val_macro_f1_pct']:.4f} | {r['test_accuracy_pct']:.4f} | {r['test_macro_f1_pct']:.4f} |")
    lines+=['','## 各数据集实际锚点数','',
        '| 规则 | '+' | '.join(DATASETS)+' |','|---|'+'---:|'*4]
    for policy in POLICIES:
        rr={r['dataset']:r for r in details if r['policy']==policy}
        lines.append('| '+LABELS[policy]+' | '+' | '.join(str(rr[d]['anchors']) for d in DATASETS)+' |')
    lines+=['','## 各数据集测试 Accuracy','',
        '三 seed 均值 ± 样本标准差，单位为百分数；只作结果报告，不用于规则选择。','',
        '| 规则 | '+' | '.join(DATASETS)+' |','|---|'+'---:|'*4]
    for policy in POLICIES:
        rr={r['dataset']:r for r in details if r['policy']==policy}
        lines.append('| '+LABELS[policy]+' | '+' | '.join(f"{rr[d]['test_accuracy_pct']:.2f} ± {rr[d]['test_accuracy_sd_pp']:.2f}" for d in DATASETS)+' |')
    if geometry:
        lines+=['','## 几何恢复聚合结果','','| 规则 | 平均锚点数 | 归一化验证 dG，越低越好 |','|---|---:|---:|']
        for r in sorted(geometry,key=lambda r:r['mean_anchors']):
            lines.append(f"| {r['label']} | {r['mean_anchors']:.2f} | {r['relative_validation_dG']:.6f} |")
        testfile=GEOM/'selected_test.json'
        if testfile.exists():
            test=json.loads(testfile.read_text())
            assert test['test_used_to_choose_policies'] is False
            lines+=['',
                '几何恢复独立测试仅评估事先由验证指标确定的规则：'+', '.join(k+' = '+LABELS[v] for k,v in test['choices'].items())+'。',
                f"每个数据集/图的测试 dG 均值与标准差见 `{GEOM/'selected_test_summary.csv'}`；未重新使用验证节点拟合模型。"]
    lines+=['','## 前沿与增量收益','']
    cases=[('下游 Accuracy—锚点数',down,'mean_anchors','val_accuracy_pct',True),
        ('下游 Macro-F1—锚点数',down,'mean_anchors','val_macro_f1_pct',True),
        ('下游 Accuracy—距离特征规模',down,'total_positional_mib','val_accuracy_pct',True)]
    if geometry:cases.append(('几何恢复',geometry,'mean_anchors','relative_validation_dG',False))
    for name,rows,cost,metric,maximize in cases:
        ff=front(rows,cost,metric,maximize)
        lines.append('- '+name+'：'+', '.join(LABELS[r['policy']] for r in ff)+'。')
    lines+=['','## 不同容差下的预算选择','',
        '以下是给定验证容差后，选择最小平均锚点数量的结果；容差是实用偏好，不是显著性检验。全部成本口径和几何相对误差容差见 budget_choices.csv。','',
        '| 允许比最佳验证 Accuracy 低 (pp) | 最小预算规则 | 平均锚点数 | 实际差距 (pp) |','|---:|---|---:|---:|']
    for r in choices:
        if r['task']=='downstream' and r['cost_name']=='mean_anchors':
            lines.append(f"| {r['tolerance']:.2f} | {LABELS[r['policy']]} | {r['cost']:.2f} | {r['gap_to_best']:.4f} |")
    lines+=['','相邻已测前沿的单位预算增量见 frontier_marginal_gains.csv；连线和区间斜率不能当成未测预算的表现预测。','',
        '## 核验与限制','',
        ('- 156 次下游训练及 780 次几何训练均为新训练；历史图、标签划分或图缓存会复用，但逐项核验哈希与锚点前缀一致性。' if geometry else '- 已完成并审计 156 次下游新训练；几何恢复仍在运行，不报告其未完成结果。'),
        '- 下游复跑 sqrt20 对照的 12 份表示、预测与探针结果与上一批逐项比较，记录在 sqrt20_replay_audit.json；不把这一规则作视觉基准。',
        '- 几何特征与原最大预算缓存共享部分逐列完全相等；结果审计重算保存预测的训练/验证 dG、检查锚点、权重形状、特征哈希和训练轮数。',
        '- GPU 1 与 GPU 3 均为 A100；几何任务中途仅调整调度到两张 GPU，原数值源码与实验标识保留，实际设备与调度 provenance 单独记录在 runtime_resume.json。',
        '- 成本使用锚点数或单份 float32 距离矩阵规模，非训练耗时或峰值显存。缓存复用和共享 GPU 阻止严格运行时间比较。',
        '- 数量也改变位置投影容量与后续初始化随机流。只有三个 seed、固定下游标签划分，不能宣称显著性或普遍最优。',
        '- 这是观察旧结果后的探索性扩展；验证集用于开发，不能将测试集排序作为下一轮挑选依据。','']
    (OUT/('REPORT.md' if geometry else 'DOWNSTREAM_REPORT.md')).write_text('\n'.join(lines))


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--downstream-only',action='store_true');args=parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    down,details=downstream_data();geometry=None if args.downstream_only else geometry_data()
    write_csv('downstream_points.csv',down);write_csv('downstream_dataset_points.csv',details)
    if geometry:write_csv('geometry_points.csv',geometry)
    cases=[('downstream_accuracy_anchors',down,'mean_anchors','val_accuracy_pct',True),
           ('downstream_f1_anchors',down,'mean_anchors','val_macro_f1_pct',True),
           ('downstream_accuracy_memory',down,'total_positional_mib','val_accuracy_pct',True)]
    if geometry:cases.append(('geometry',geometry,'mean_anchors','relative_validation_dG',False))
    memberships=[];gains=[];frontiers={}
    for task,rows,cost,metric,maximize in cases:
        ff=front(rows,cost,metric,maximize);keys={r['policy'] for r in ff};frontiers[task]=[r['policy'] for r in ff]
        memberships.extend(dict(task=task,policy=r['policy'],cost_name=cost,cost=r[cost],metric_name=metric,metric=r[metric],pareto=r['policy'] in keys) for r in rows)
        for a,b in zip(ff[:-1],ff[1:]):
            gain=(b[metric]-a[metric])*(1 if maximize else -1);delta=b[cost]-a[cost]
            if delta>0:gains.append(dict(task=task,from_policy=a['policy'],to_policy=b['policy'],added_cost=delta,gain=gain,gain_per_100_added_cost=100*gain/delta))
    write_csv('pareto_membership.csv',memberships);write_csv('frontier_marginal_gains.csv',gains)
    replay=control_audit()
    fonts=[f for f in font_manager.fontManager.ttflist if 'Noto Sans CJK' in f.name];assert fonts
    plt.rcParams.update({'font.family':fonts[0].name,'font.size':10.5,'axes.unicode_minus':False,
        'text.color':INK,'axes.labelcolor':INK,'pdf.fonttype':42,'svg.fonttype':'path'})
    choices=tolerance_choices(down,geometry)
    plots(down,details,geometry);report(down,details,geometry,choices)
    sources=[DOWN/f for f in ['summary.csv','all_metrics.csv','resource_summary.csv','fresh_audit.json','config.json']]
    if geometry:sources += [GEOM/f for f in ['validation_summary.csv','selection.json','fresh_audit.json','runtime_resume.json','selected_test.json']]
    sources += [HERE/'render.py',HERE/'chart_contract.json']
    write_json('provenance.json',{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources})
    write_json('chart_contract.json',json.loads((HERE/'chart_contract.json').read_text()))
    write_json('analysis.json',dict(status='complete' if geometry else 'downstream_complete_geometry_pending',
        test_used_for_selection=False,frontiers=frontiers,downstream_fits=156,geometry_fits=780 if geometry else None))
    write_json('qa.json',dict(downstream_seed_replay=True,geometry_source_ranking_replay=bool(geometry),
        historical_sqrt20_exact=replay['all_exact'],label_layout=LABEL_QA,visual_inspection='pending'))
    print(json.dumps(dict(output=str(OUT),frontiers=frontiers,label_layout=LABEL_QA),ensure_ascii=False,indent=2))


if __name__=='__main__':main()
