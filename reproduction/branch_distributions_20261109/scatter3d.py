"""Lift existing 2D branch coordinates into categorical 3D layers for display."""
import argparse
import json
import shutil
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from matplotlib.offsetbox import AnchoredOffsetbox, HPacker, TextArea
from mpl_toolkits.mplot3d import proj3d
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np

from run import ROOT, DATASETS, LABELS, configure_fonts, digest, write_csv

KEYS = ['Y_main', 'Y_anchor', 'X_hat']
COLORS = ['#FEB4CD', '#94E5FC', '#FFEBAE']
EDGE_COLORS = ['#E36B96', '#39B9DC', '#D8AE38']
TEXT_COLORS = ['#A83D65', '#237C95', '#91701B']
DISPLAY_NAMES = {'swissroll2d': '2D Swiss Roll'}
OPACITIES = [.40, .55, 1.0]


def plot(case, output):
    fig = plt.figure(figsize=(10, 8.5))
    ax = fig.add_subplot(111, projection='3d')
    ax.set_proj_type('persp')
    limits = np.array(case['limits'])
    for level, (xy, color, label) in enumerate(zip(case['xy'], COLORS, LABELS)):
        xy = np.asarray(xy)
        ax.scatter(xy[:, 0], xy[:, 1], np.full(len(xy), level), s=3,
                   c=case['node_color'], cmap='viridis', vmin=0, vmax=1,
                   alpha=OPACITIES[level], linewidths=0, depthshade=False, rasterized=True)
        x0, x1 = limits[0]; y0, y1 = limits[1]
        corners = [(x0,y0,level-.015),(x1,y0,level-.015),
                   (x1,y1,level-.015),(x0,y1,level-.015)]
        ax.add_collection3d(Poly3DCollection([corners], facecolors=color,
                                           edgecolors='none', alpha=.15))
        ax.plot([x0, x1, x1, x0, x0], [y0, y0, y1, y1, y0], [level]*5,
                color=EDGE_COLORS[level], alpha=.85, linewidth=1.1)
    ax.set_xlim(limits[0]); ax.set_ylim(limits[1]); ax.set_zlim(-.15, 2.15)
    ax.set_box_aspect((1, 1, 1.2))
    ax.set_xlabel('x', labelpad=8); ax.set_ylabel('y', labelpad=8)
    ax.set_zticks([])
    ax.zaxis.line.set_visible(False)
    ax.xaxis.set_major_locator(MaxNLocator(4)); ax.yaxis.set_major_locator(MaxNLocator(4))
    ax.view_init(elev=19, azim=-57)
    ax.grid(True)
    for axis in [ax.xaxis, ax.yaxis, ax.zaxis]:
        axis.pane.fill = False
        axis._axinfo['grid'].update(color='#e3e7eb', linewidth=.5)
    graph = 'E-ball' if case['graph']=='EBALL' else 'KNN'
    display = DISPLAY_NAMES.get(case['dataset'], case['dataset'])
    fig.suptitle(f"GeoAnD | {display} | {graph} | seed {case['seed']}", fontsize=16, y=.975)
    pieces = [TextArea(text, textprops=dict(color=color, fontsize=15)) for text, color in
              zip([LABELS[0], ' + ', LABELS[1], ' = ', LABELS[2]],
                  [TEXT_COLORS[0], '#59616B', TEXT_COLORS[1], '#59616B', TEXT_COLORS[2]])]
    equation = AnchoredOffsetbox(loc='upper center', child=HPacker(children=pieces, align='center', pad=0, sep=5),
                                frameon=False, bbox_to_anchor=(.5, .941), bbox_transform=fig.transFigure, borderpad=0)
    fig.add_artist(equation)
    fig.text(.5, .018, 'Same node, same color (GT x rank)  ·  Shared transform and scale  ·  Height identifies the branch',
             ha='center', fontsize=10, color='#64717d')
    fig.subplots_adjust(left=.02, right=.79, bottom=.09, top=.91)
    # Place branch labels in a dedicated right column rather than on the z axis.
    fig.canvas.draw()
    x1, y1 = limits[0, 1], limits[1, 1]
    label_y = []
    for level, (label, color) in enumerate(zip(LABELS, TEXT_COLORS)):
        px, py, _ = proj3d.proj_transform(x1, y1, level, ax.get_proj())
        fx, fy = fig.transFigure.inverted().transform(ax.transData.transform((px, py)))
        label_y.append(fy)
        ax.annotate(label, xy=(fx, fy), xycoords=fig.transFigure,
                    xytext=(.815, fy), textcoords=fig.transFigure,
                    ha='left', va='center', fontsize=12, color=color,
                    arrowprops=dict(arrowstyle='-', color='#bdc6ce', linewidth=.7),
                    annotation_clip=False)
    for symbol, fy in zip(['+', '='], [(label_y[0]+label_y[1])/2, (label_y[1]+label_y[2])/2]):
        fig.text(.87, fy, symbol, fontsize=17, ha='center', va='center', color='#59616B')
    for ext in ['png', 'pdf']:
        fig.savefig(output / f"{case['dataset']}_{case['graph'].lower()}_3d.{ext}", dpi=180, facecolor='white')
    plt.close(fig)


HTML = '''<!doctype html><html><head><meta charset="utf-8"><title>GeoAnD 3D layers</title>
<style>@font-face{font-family:GeoHelvetica;src:url('HelveticaNeue-Regular.otf')}body{font-family:GeoHelvetica,'Helvetica Neue',sans-serif;margin:24px;color:#17212b}h1{font-weight:400;margin-bottom:8px}p{line-height:1.5}select,button{font:inherit;padding:8px 12px;margin-right:12px}code{font-family:Monaco,monospace}#plot{height:78vh;min-height:580px}.muted{color:#5d6975}</style>
<script src="plotly.min.js"></script></head><body>
<h1>Density branch + Anchor branch = Output</h1>
<p>Same orthogonal transform and x/y scale for all outputs. The z axis identifies branches, not spatial depth.</p>
<label>Dataset <select id="dataset"></select></label>
<label>Graph <select id="graph"><option value="EBALL">E-ball</option><option value="KNN">KNN</option></select></label>
<label>Color <select id="color"><option value="node">Same-node identity</option><option value="branch">Branch</option></select></label>
<label>View <select id="view"><option value="layers">Layer comparison</option><option value="top">Top view</option><option value="side">Side view</option></select></label>
<button id="reset">Reset view</button><span id="downloads"></span>
<div id="plot"></div><p class="muted">Drag to rotate; scroll to zoom. Click a legend entry to hide a layer. Hover to inspect a node. Node-identity colors use ground-truth x rank and are shared across all layers.</p>
<script id="data" type="application/json">__DATA__</script>
<script>
const cases=JSON.parse(document.getElementById('data').textContent);
const names=['Density branch','Anchor branch','Output'];
const colors=['#FEB4CD','#94E5FC','#FFEBAE'];
const edges=['#E36B96','#39B9DC','#D8AE38'];
const displayName=name=>name==='swissroll2d'?'2D Swiss Roll':name;
const dataset=document.getElementById('dataset'),graph=document.getElementById('graph'),mode=document.getElementById('color');
[...new Set(cases.map(c=>c.dataset))].forEach(name=>dataset.add(new Option(displayName(name),name)));
dataset.value='swissroll2d';
const cameras={layers:{eye:{x:1.6,y:-1.8,z:1.0},projection:{type:'perspective'}},
 top:{eye:{x:0,y:0,z:2.5},up:{x:0,y:1,z:0},projection:{type:'orthographic'}},
 side:{eye:{x:0,y:-2.5,z:.15},projection:{type:'orthographic'}}};
const view=document.getElementById('view');
function draw(){
 const c=cases.find(c=>c.dataset===dataset.value&&c.graph===graph.value),node=mode.value==='node';
 const traces=c.xy.map((xy,i)=>({type:'scatter3d',mode:'markers',name:names[i],legendgroup:names[i],
  x:xy.map(p=>p[0]),y:xy.map(p=>p[1]),z:xy.map(()=>i),customdata:xy.map((p,n)=>n),
  marker:{size:2,color:node?c.node_color:colors[i],colorscale:'Viridis',cmin:0,cmax:1,opacity:[.40,.55,1][i],
   showscale:node&&i===2,colorbar:{x:1.04,len:.5,y:.3,title:{text:'GT x rank'},tickvals:[0,.5,1],ticktext:['0%','50%','100%']}},
  hovertemplate:'Node %{customdata}<br>x=%{x:.5g}<br>y=%{y:.5g}<extra>'+names[i]+'</extra>'}));
 c.xy.forEach((xy,i)=>{
  const [x0,x1]=c.limits[0],[y0,y1]=c.limits[1];
  traces.push({type:'mesh3d',x:[x0,x1,x1,x0],y:[y0,y0,y1,y1],z:[i-.015,i-.015,i-.015,i-.015],
   i:[0,0],j:[1,2],k:[2,3],color:colors[i],opacity:.15,showlegend:false,legendgroup:names[i],hoverinfo:'skip'});
  traces.push({type:'scatter3d',mode:'lines',x:[x0,x1,x1,x0,x0],y:[y0,y0,y1,y1,y0],z:[i,i,i,i,i],
   line:{color:edges[i],width:3},showlegend:false,legendgroup:names[i],hoverinfo:'skip'});
 });
 const layout={title:{text:displayName(c.dataset)+' | '+(c.graph==='EBALL'?'E-ball':'KNN')+' | seed '+c.seed},
  font:{family:'GeoHelvetica, Helvetica Neue, sans-serif',size:13},margin:{l:0,r:190,t:65,b:0},
  legend:{orientation:'v',x:1.02,y:1,xanchor:'left',yanchor:'top'},uirevision:c.dataset+c.graph,
  scene:{xaxis:{title:{text:'x'},range:c.limits[0],showbackground:false,showgrid:false,zeroline:false},
   yaxis:{title:{text:'y'},range:c.limits[1],showbackground:false,showgrid:false,zeroline:false},
   zaxis:{title:{text:''},range:[-.15,2.15],showticklabels:false,ticks:'',showline:false,showbackground:false,showgrid:false,zeroline:false},
   aspectmode:'manual',aspectratio:{x:1,y:1,z:1.2},camera:cameras[view.value]}};
 Plotly.react('plot',traces,layout,{responsive:true,displaylogo:false});
 const stem=c.dataset+'_'+c.graph.toLowerCase()+'_3d';
 document.getElementById('downloads').innerHTML='<a href="'+stem+'.png">PNG</a> · <a href="'+stem+'.pdf">PDF</a>';
}
dataset.onchange=graph.onchange=mode.onchange=draw;
view.onchange=()=>Plotly.relayout('plot',{'scene.camera':cameras[view.value]});
document.getElementById('reset').onclick=()=>Plotly.relayout('plot',{'scene.camera':cameras[view.value]});
document.fonts.ready.then(draw);
</script></body></html>'''


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,default=ROOT/'task/geoand/outputs/branch_scatter_shared_seed0_20261109')
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--plotly-js',type=Path,required=True)
    args=parser.parse_args()
    manifest=json.loads((args.source/'completion.json').read_text())
    assert manifest['complete'] and args.plotly_js.is_file()
    out=args.output.resolve();out.mkdir(parents=True,exist_ok=False)
    configure_fonts()
    cases=[];audit=[]
    for dataset in DATASETS:
        for graph in ['EBALL','KNN']:
            path=args.source/f'{dataset}_{graph.lower()}_scatter.npz'
            with np.load(path) as z:
                xy=[z[k] for k in KEYS]
                np.testing.assert_allclose(xy[0]+xy[1],xy[2],rtol=2e-6,atol=2e-6)
                xyz=[np.column_stack((v,np.full(len(v),i))) for i,v in enumerate(xy)]
                for i,v in enumerate(xyz):
                    np.testing.assert_array_equal(v[:,:2],xy[i])
                    assert np.all(v[:,2]==i)
                np.savez_compressed(out/f'{dataset}_{graph.lower()}_layers.npz',
                    **dict(zip(KEYS,xyz)),node_color=z['node_color'],rotation=z['rotation'],axis_limits=z['axis_limits'])
                case=dict(dataset=dataset,graph=graph,seed=manifest['seed'],xy=[v.tolist() for v in xy],
                          limits=z['axis_limits'].tolist(),node_color=z['node_color'].tolist())
            plot(case,out);cases.append(case)
            audit.append(dict(dataset=dataset,graph=graph,nodes=len(xy[0]),source_sha256=digest(path),
                              xy_max_change=0,z_meaning='categorical branch layer: 0=density,1=anchor,2=final'))
            print(f'{dataset}/{graph}: 3D layers saved; original x/y unchanged',flush=True)
    shutil.copy2(args.plotly_js,out/'plotly.min.js')
    from run import TEXT_FONT
    shutil.copy2(TEXT_FONT,out/'HelveticaNeue-Regular.otf')
    (out/'index.html').write_text(HTML.replace('__DATA__',json.dumps(cases,separators=(',',':'))))
    write_csv(out/'audit.csv',audit)
    (out/'README.md').write_text('# GeoAnD 3D layered display\n\n'
        'Open index.html for all 20 cases with interactive rotation, zoom, branch toggles and optional '
        'shared-node coloring. Plotly JS and font are local; no network is required.\n\n'
        'x/y are unchanged from the original shared-transform 2D plots. z=0/1/2 labels '
        'Density branch / Anchor branch / Output. It is NOT a recovered third dimension. '
        'The additive relation holds for x/y only, not the categorical z coordinates. '
        'All nodes are included. Static PNG/PDF and the default interactive view use shared viridis '
        'node colors (ground-truth x rank); the same node has the same color in all layers. '
        'Layer fills: pink #FEB4CD, cyan #94E5FC, yellow #FFEBAE at 15% opacity; '
        '*_layers.npz contains plotted xyz data.\n')
    (out/'completion.json').write_text(json.dumps(dict(complete=True,cases=len(cases),seed=manifest['seed'],
        source=str(args.source.resolve()),script_sha256=digest(Path(__file__)),plotly_js_sha256=digest(out/'plotly.min.js'),
        xy_transformation='none beyond the already saved common orthogonal alignment',
        z_semantics='categorical branch layer; not learned geometry',font='Helvetica Neue Regular',
        colors=dict(zip(KEYS,COLORS)),edge_colors=EDGE_COLORS,plane_opacity=.15,point_colors='viridis; shared ground-truth x rank across all layers',
        labels=LABELS,showcase='swissroll2d',showcase_label='2D Swiss Roll',opacities=OPACITIES,
        projection='perspective',elevation=19,azimuth=-57,
        box_aspect=[1,1,1.2],code_font='Monaco',language='English'),indent=2))
    print(f'Completed: {out}',flush=True)


if __name__=='__main__':
    main()
