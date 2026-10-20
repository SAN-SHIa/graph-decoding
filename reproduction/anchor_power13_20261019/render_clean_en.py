"""Clean English Pareto figures with increasing budgets and stable rule colors."""
import hashlib
import json
from pathlib import Path
import re

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
from matplotlib.text import Text

import render as source

HERE=Path(__file__).resolve().parent
INPUT=source.OUT
OUTPUT=source.PROJECT/'task/geoand/outputs/anchor_power13_clean_en_20261019'
BG,INK,FRONTIER='#FAF9F5','#303632','#6C9A77'
COLORS=dict(zip(source.POLICIES,[
    '#0072B2','#E69F00','#009E73','#D55E00','#CC79A7','#56B4E9','#6A3D9A',
    '#A6761D','#E31A1C','#66A61E','#17BECF','#E7298A','#666666']))
LABELS={p:(r'$\lceil\sqrt{N}\rceil$' if p=='sqrt1' else r'$\lceil '+p[4:]+r'\sqrt{N}\rceil$')
    if p.startswith('sqrt') else r'$\lceil N^{'+p[5:].replace('_','/')+r'}\rceil$' for p in source.POLICIES}
QA=[]


def marker(policy):
    return 'o' if policy.startswith('sqrt') else 'D'


def build(rows,cost,metric,config,geometry=False):
    assert len(rows)==13 and {r['policy'] for r in rows}==set(source.POLICIES)
    fig,ax=plt.subplots(figsize=(11.6,7.2),facecolor=BG)
    fig.subplots_adjust(left=.105,right=.745,bottom=.14,top=.91)
    ax.set_facecolor(BG)
    ax.set_title(config,loc='left',fontsize=12,color=INK,pad=15,fontweight='normal')
    ax.set_xscale('log')
    minimum=min(r[cost] for r in rows);maximum=max(r[cost] for r in rows)
    ax.set_xlim(minimum/1.18,maximum*1.18)
    ticks=[10,20,30,50,70,100,150,200,300,500,700,1000,1500,2000,3000,5000,7000,10000]
    available=[t for t in ticks if minimum/1.18<t<maximum*1.18]
    selected=[]
    for value in available:
        if not selected or value/selected[-1]>=1.48:selected.append(value)
    ax.xaxis.set_major_locator(FixedLocator(selected))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda value,pos:f'{int(value):,}'))
    ax.xaxis.set_minor_locator(NullLocator())
    sd='val_accuracy_sd_pp'
    low=min(r[metric]-(0 if geometry else r[sd]) for r in rows)
    high=max(r[metric]+(0 if geometry else r[sd]) for r in rows)
    padding=(high-low)*.12
    ax.set_ylim((high+padding,low-padding) if geometry else (low-padding,high+padding))
    ymin,ymax=sorted(ax.get_ylim())
    ax.yaxis.set_major_locator(FixedLocator([t for t in ax.get_yticks() if ymin<=t<=ymax]))
    ax.grid(axis='y',color='#E0E1DA',linestyle=(0,(2,4)),linewidth=.7)
    ax.set_axisbelow(True)
    ax.spines[['top','right']].set_visible(False)
    for side in ['left','bottom']:
        ax.spines[side].set_color('#BDC2BB');ax.spines[side].set_linewidth(.85)
    ax.tick_params(labelsize=11,color='#BDC2BB',labelcolor='#5C645E',length=3,pad=7)
    frontier=source.front(rows,cost,metric,maximize=not geometry)
    ax.plot([r[cost] for r in frontier],[r[metric] for r in frontier],color=FRONTIER,linewidth=1.65,zorder=2)
    for row in rows:
        policy=row['policy'];color=COLORS[policy]
        if not geometry:
            ax.errorbar(row[cost],row[metric],yerr=row[sd],fmt='none',ecolor=color,
                alpha=.32,elinewidth=.9,capsize=3,zorder=1)
        if policy.startswith('sqrt'):
            ax.scatter(row[cost],row[metric],s=69,marker='o',color=color,
                edgecolors='#FFFFFF',linewidths=.8,zorder=4)
        else:
            # Open diamonds preserve both colors when a power-law point nearly
            # coincides with a square-root point; coordinates are never jittered.
            ax.scatter(row[cost],row[metric],s=76,marker='D',facecolors='none',
                edgecolors=color,linewidths=1.7,zorder=5)
    ax.set_xlabel('Mean number of anchors (log scale)' if geometry else 'Number of anchors (log scale)',fontsize=12,labelpad=13)
    ax.set_ylabel('Normalized validation dG (lower is better)' if geometry else 'Validation accuracy (%)',fontsize=12,labelpad=13)
    handles=[Line2D([],[],color=COLORS[p],marker=marker(p),
        markerfacecolor=COLORS[p] if p.startswith('sqrt') else 'none',
        markeredgecolor='white' if p.startswith('sqrt') else COLORS[p],
        markeredgewidth=.7 if p.startswith('sqrt') else 1.5,
        markersize=8,linestyle='none',label=LABELS[p]) for p in source.POLICIES]
    handles.append(Line2D([],[],color=FRONTIER,linewidth=1.65,label='Pareto frontier'))
    legend=ax.legend(handles=handles,title='Anchor rule',loc='center left',bbox_to_anchor=(1.045,.5),
        frameon=False,fontsize=12,title_fontsize=11,handlelength=1.45,handletextpad=.7,
        labelspacing=.65,borderaxespad=0)
    legend.get_title().set_color('#616962')
    fig.canvas.draw();renderer=fig.canvas.get_renderer()
    # English/math only. Configuration is the only title; no figure-level footer text.
    texts=[artist for artist in fig.findobj(Text) if artist.get_visible() and artist.get_text()]
    assert not any(re.search(r'[\u4e00-\u9fff]',artist.get_text()) for artist in texts)
    assert not fig.texts
    figure_box=fig.bbox
    clipped=[]
    for artist in texts:
        box=artist.get_window_extent(renderer)
        if box.width>0 and box.height>0 and (box.x0<0 or box.y0<0 or box.x1>figure_box.x1 or box.y1>figure_box.y1):
            clipped.append(artist.get_text())
    assert ax.get_xlim()[0]<ax.get_xlim()[1]
    assert len(legend.get_texts())==14
    QA.append(dict(configuration=config,rules=13,unique_rule_colors=len(set(COLORS.values())),
        increasing_x_axis=True,english_only=True,no_footer_or_point_callouts=True,
        clipped_text=clipped,frontier=[r['policy'] for r in frontier]))
    return fig


def main():
    assert json.loads((INPUT/'analysis.json').read_text())['status']=='complete'
    for name,digest in json.loads((INPUT/'provenance.json').read_text()).items():
        assert hashlib.sha256(Path(name).read_bytes()).hexdigest()==digest
    assert len(COLORS)==13 and len(set(COLORS.values()))==13
    OUTPUT.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'text.color':INK,
        'axes.labelcolor':INK,'pdf.fonttype':42,'svg.fonttype':'path','axes.unicode_minus':False})
    geometry=source.read_csv(INPUT/'geometry_points.csv')
    for row in geometry:
        for field in ['mean_anchors','relative_validation_dG']:row[field]=float(row[field])
    details=source.read_csv(INPUT/'downstream_dataset_points.csv')
    for row in details:
        for field in ['nodes','anchors']:row[field]=int(row[field])
        for field in ['val_accuracy_pct','val_accuracy_sd_pp']:row[field]=float(row[field])
    specs=[('geometry_pareto',geometry,'mean_anchors','relative_validation_dG',
        'Geometry | 10 datasets, 2 graphs | 3 seeds',True)]
    for dataset in source.DATASETS:
        rows=[r for r in details if r['dataset']==dataset]
        specs.append((dataset+'_pareto',rows,'anchors','val_accuracy_pct',
            f"{dataset} | N = {rows[0]['nodes']:,} | 3 seeds, mean ± SD",False))
    with PdfPages(OUTPUT/'all_pareto_figures.pdf') as pdf:
        for name,rows,cost,metric,config,is_geometry in specs:
            fig=build(rows,cost,metric,config,is_geometry)
            for extension in ['png','pdf','svg']:fig.savefig(OUTPUT/f'{name}.{extension}',dpi=220,facecolor=BG)
            pdf.savefig(fig,facecolor=BG);plt.close(fig)
    for name in ['geometry_points.csv','downstream_dataset_points.csv']:
        (OUTPUT/name).write_bytes((INPUT/name).read_bytes())
    contract=HERE/'clean_en_contract.json'
    (OUTPUT/'chart_contract.json').write_text(contract.read_text())
    sources=[INPUT/'geometry_points.csv',INPUT/'downstream_dataset_points.csv',INPUT/'analysis.json',
        HERE/'render_clean_en.py',HERE/'render.py',contract]
    (OUTPUT/'provenance.json').write_text(json.dumps({str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},indent=2)+'\n')
    (OUTPUT/'rule_colors.json').write_text(json.dumps(COLORS,indent=2)+'\n')
    (OUTPUT/'qa.json').write_text(json.dumps(dict(source_hashes_verified=True,numeric_coordinates_unchanged=True,
        panels=QA,visual_inspection='pending',standalone_figures=5,combined_pdf_pages=5),indent=2)+'\n')
    notes=['# Clean English Pareto figures','',
        'Five separate figures: one aggregate geometry figure, plus Cora, CiteSeer, PubMed and Photo individually.',
        'Budgets increase from left to right on a labeled logarithmic axis. Geometry retains the previous inverted normalized dG axis.',
        'All thirteen rules have distinct stable colors across every figure. Filled circles identify square-root rules; open diamonds identify other powers, preserving both colors at near-coincident coordinates.',
        'Only a short configuration line, axis labels and a right-side rule legend remain. No footer, point callouts or narrative title.',
        'Downstream error bars show three-seed sample SD, not confidence intervals. Geometry has no aggregate confidence interval.',
        'Geometry includes eight datasets with 5000 nodes, grid with 4900, and adult with 2490. Its metric retains condition-wise normalization before aggregation.',
        'All formulas round up and cap at N. No new training, metric transformation, frontier selection or fixed-count baseline.',
        'The Pareto line connects measured validation means only. Log spacing affects visual curvature; it does not establish a unique knee.',
        f'Source report: {INPUT/"REPORT.md"}',
        f'Reproduce: /home/lirq/anaconda3/bin/python {HERE/"render_clean_en.py"}','']
    (OUTPUT/'README.md').write_text('\n\n'.join(notes))
    print(json.dumps(dict(output=str(OUTPUT),panels=QA),indent=2))


if __name__=='__main__':main()
