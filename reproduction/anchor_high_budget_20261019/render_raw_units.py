"""Plot five-seed raw validation dG in scientific units without reference normalization."""
import argparse
import csv
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import zipfile

import numpy as np

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('high_budget_analysis',HERE/'analyze.py')
analysis=importlib.util.module_from_spec(spec);spec.loader.exec_module(analysis)
OUT=analysis.PROJECT/'task/geoand/outputs/anchor_high_budget_raw_units_20261020'

def main():
    global OUT
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--linear-x',action='store_true',help='Use a linear geometry budget axis from zero; preserve raw measurements.')
    args=parser.parse_args()
    if args.linear_x:
        OUT=analysis.PROJECT/'task/geoand/outputs/anchor_high_budget_linear_units_20261020'
    OUT.mkdir(parents=True,exist_ok=True)
    records,audit=analysis.collect('geometry')
    geometry,conditions,raw=analysis.geometry_data(records)
    downstream,downaudit=analysis.collect('downstream')
    details,macro,downraw=analysis.downstream_data(downstream)
    analysis.verify_previous_points(geometry,details)
    for point in geometry:
        values=[r['val_dG_mean'] for r in conditions if r['policy']==point['policy']]
        assert len(values)==20 and min(values)>0
        point['raw_validation_dG_geomean']=float(np.exp(np.log(values).mean()))
    # Removing the common normalization factor must preserve ratios and ranking.
    ratios=[r['raw_validation_dG_geomean']/r['normalized_validation_dG'] for r in geometry]
    np.testing.assert_allclose(ratios,ratios[0],rtol=1e-12)
    assert sorted(geometry,key=lambda r:r['normalized_validation_dG'])==sorted(geometry,key=lambda r:r['raw_validation_dG_geomean'])
    analysis.csv_write(OUT/'geometry_points.csv',geometry)
    analysis.csv_write(OUT/'geometry_conditions.csv',conditions)
    analysis.csv_write(OUT/'geometry_validation_seeds.csv',raw)
    analysis.csv_write(OUT/'downstream_points.csv',details)
    panels=analysis.plots(geometry,details,OUT,geometry_metric='raw_validation_dG_geomean',
                          geometry_xscale='linear' if args.linear_x else 'log')
    best=min(geometry,key=lambda r:r['raw_validation_dG_geomean'])
    note=['# 几何恢复：原始验证误差','',
        '纵轴显示原始验证 dG，采用 ×10⁻³ 科学计数法。例如刻度 3 表示 dG=0.003。',
        '先对每个数据集/构图条件取五个 seed 的原始 dG 算术平均，再对 20 个条件取等权几何平均。',
        'G(m) = exp[(1/20) Σ_c log((1/5) Σ_s dG(c,s,m))]。不除以基准或规则平均，不归一化为 1。',
        ('横轴为平均实际锚点数，使用从 0 开始、从左到右递增的线性刻度。' if args.linear_x else
         '横轴仍为平均实际锚点数，对数刻度从左向右递增。')+'纵轴线性显示，以较低误差在上方呈现。',
        '21 个测量点原值保留；绿线连接验证均值的 Pareto 前沿，不拟合饱和曲线，也不添加测量范围外的水平线。',
        '10 个数据集 × EBALL/KNN；每条规则 5 个 seed。断连 clusters 仍按既定协议排除。',
        '不同数据集的原始误差范围约 10⁻⁴ 到 10⁻¹，汇总值不代表每个数据集都具有相同误差数量级。',
        '沿用几何平均与等权条件，去掉共同参照后，所有规则的误差比、排序与 Pareto 前沿保持一致。',
        '数值为旋转/反射对齐后的平均平方重建误差（dG），不是平均欧氏距离。',
        '下游四个数据集仍分别显示验证 Accuracy 均值及五 seed 标准差。',
        '保持 Helvetica Neue Regular、Computer Modern 数学字体、黑色 Regular 标题、无底部小字。','',
        '| 规则 | 平均锚点数 | 原始验证 dG 的条件几何平均 |','|---|---:|---:|']
    for r in sorted(geometry,key=lambda r:r['mean_anchors']):
        note.append(f"| {r['formula']} | {r['mean_anchors']:.1f} | {r['raw_validation_dG_geomean']:.8g} |")
    note+=['',f"最低汇总误差：{best['formula']}，dG={best['raw_validation_dG_geomean']:.8g}。",'']
    (OUT/'README.md').write_text('\n'.join(note))
    fonts=subprocess.check_output(['pdffonts',str(OUT/'all_arena_figures.pdf')],text=True)
    pdfinfo=subprocess.check_output(['pdfinfo',str(OUT/'all_arena_figures.pdf')],text=True)
    assert 'Pages:          5' in pdfinfo and 'HelveticaNeue' in fonts and 'Cmmi10' in fonts
    (OUT/'embedded_fonts.txt').write_text(fonts+'\n'+pdfinfo)
    qa=dict(geometry=audit,downstream=downaudit,panels=panels,visual_inspection='pending',
        reference_normalization_used_for_plot=False,raw_error_aggregation='geometric mean of 20 condition five-seed arithmetic means',
        axis_multiplier=0.001,geometry_xscale='linear' if args.linear_x else 'log',
        measured_points_unchanged=True,saturation_fit_used=False,
        previous_error_ratios_and_ranking_preserved=True,combined_pdf_pages=5)
    (OUT/'qa.json').write_text(json.dumps(qa,indent=2)+'\n')
    sources=analysis.SOURCES|{Path(__file__).resolve(),HERE/'analyze.py',analysis.STYLE,
        HERE/'budget_rules.py',analysis.style.SKILL/'scripts/render.py',analysis.style.TEXT_FONT}
    (OUT/'provenance.json').write_text(json.dumps({str(p):analysis.sha(p) for p in sorted(sources)},indent=2)+'\n')
    bundle=OUT/'anchor_21rules_raw_units.zip'
    with zipfile.ZipFile(bundle,'w',compression=zipfile.ZIP_DEFLATED) as z:
        for path in sorted(OUT.iterdir()):
            if path.is_file() and path!=bundle:z.write(path,arcname='anchor_21rules_raw_units/'+path.name)
    print(json.dumps(best,indent=2));print(OUT)

if __name__=='__main__':main()
