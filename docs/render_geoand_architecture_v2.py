"""GeoAnD figure: explicit feature concatenation and tensor dimensions."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle, Rectangle

OUT = Path(__file__).resolve().parent
matplotlib.rcParams.update({'font.family': 'DejaVu Sans', 'svg.fonttype': 'none'})
fig, ax = plt.subplots(figsize=(26, 9.2), facecolor='white')
ax.set_xlim(0, 2600)
ax.set_ylim(920, 0)
ax.axis('off')
INK, MUTED = '#213249', '#596b7e'
BLUE, BLUE_BG = '#3285b8', '#edf7ff'
ROSE, ROSE_BG = '#c65987', '#fff0f6'
GOLD, GOLD_BG = '#c69432', '#fff7e3'
GRAY_BG = '#f3f5f8'

def text(x, y, s, size=13, color=INK, weight='normal', ha='center'):
    ax.text(x, y, s, ha=ha, va='center', fontsize=size, color=color,
            weight=weight, linespacing=1.4, zorder=6)

def rect(x, y, w, h, fill='white', edge='#a9b6c4', dashed=False):
    ax.add_patch(FancyBboxPatch((x,y), w,h, boxstyle='round,pad=0,rounding_size=10',
        facecolor=fill, edgecolor=edge, linewidth=1.3,
        linestyle=(0,(4,3)) if dashed else '-', zorder=1))

def box(x, y, w, h, s, fill='white', edge='#a9b6c4', size=13):
    rect(x,y,w,h,fill,edge)
    text(x+w/2,y+h/2,s,size)

def arrow(a,b,color=MUTED,lw=1.6):
    ax.add_patch(FancyArrowPatch(a,b,arrowstyle='-|>',mutation_scale=14,
                               lw=lw,color=color,zorder=4,shrinkA=1,shrinkB=1))

def line(a,b,color=MUTED):
    ax.plot([a[0],b[0]],[a[1],b[1]],color=color,lw=1.6,zorder=3)

def dot(x,y,color):
    ax.add_patch(Circle((x,y),4,facecolor=color,edgecolor='none',zorder=5))

text(1300,45,'GeoAnD',30,weight='bold')
text(1300,92,r'Structural $\mathbf{A}$nchors a$\mathbf{n}$d Local $\mathbf{D}$ensity Cues',17,MUTED)
text(55,145,'1  Build the input features',17,weight='bold',ha='left')
text(950,145,'2  Density-modulated message passing',17,weight='bold',ha='left')
text(1300,874,'N = number of nodes.  Every N × d label gives the full tensor shape; d is the per-node width.',12,MUTED)

# Separate the three input tensors; global counts are not labeled local cues.
box(50,190,285,105,
    'Local density cues C\ncentrality · degree · clustering\nN × 3',ROSE_BG,ROSE,13)
box(50,365,285,95,
    'Global context B\nlog1p(mean degree, N)\nN × 2',GRAY_BG,'#99a9b9',13)
box(50,575,285,125,
    'Structural anchors P\n500 landmark hop distances\nlog1p + column z-score\nN × 500',BLUE_BG,BLUE,13)

# First concat: B (2) and C (3) form exactly 5 fields.
box(390,337,120,105,'Concat\n2 + 3 = 5',GRAY_BG,'#99a9b9',13)
arrow((335,278),(390,359),ROSE)
arrow((335,412),(390,405))
arrow((510,390),(545,390))
rect(545,346,165,88,'white','#99a9b9')
ax.add_patch(Rectangle((546,347),65,86,facecolor=GRAY_BG,edgecolor='none',zorder=2))
ax.add_patch(Rectangle((611,347),98,86,facecolor=ROSE_BG,edgecolor='none',zorder=2))
text(579,390,'B\n2',13)
text(660,390,'C\n3',13,ROSE)
text(627,457,'F: N × 5',14,weight='bold')

# One shared anchor projection. Its N×32 output feeds fusion and the bypass.
box(390,575,175,125,'Linear 500 → 32\nLeakyReLU',GOLD_BG,GOLD,13)
arrow((335,638),(390,638),BLUE)
box(610,595,155,85,'Shared Hₐ\nN × 32',BLUE_BG,BLUE,14)
arrow((565,638),(610,638),BLUE)
dot(795,638,BLUE)
line((765,638),(795,638),BLUE)

# Second concat receives 5 + 32; it is never confused with a learned layer.
box(765,352,140,133,'Concat\n5 + 32 = 37\nH₀: N × 37',BLUE_BG,BLUE,13)
arrow((710,390),(765,390))
arrow((795,638),(835,485),BLUE)
text(809,554,'N × 32',11.5,BLUE,ha='left')
arrow((905,420),(950,420))

# C is broadcast above the main path to two independently learned gates.
line((335,222),(1340,222),ROSE)
text(885,198,'Same C: N × 3 → two independent gates',12.5,ROSE)
for x, cx, i in ((965,1060,1),(1245,1340,2)):
    dot(cx,222,ROSE)
    arrow((cx,222),(cx,255),ROSE)
    box(x,255,190,74,f'Linear 3 → 128\ng{i}: N × 128',ROSE_BG,ROSE,12.5)
    arrow((cx,329),(cx,365),ROSE)

# Each graph block states the output shape as well as the learned map.
box(950,365,220,143,
    'SAGEConv 37 → 128\n⊙ (1 + g₁)\nLeakyReLU\nDropout 0.3\nH₁: N × 128',BLUE_BG,BLUE,11.8)
box(1230,365,220,143,
    'SAGEConv 128 → 128\n⊙ (1 + g₂)\nLeakyReLU\nDropout 0.3\nH₂: N × 128',BLUE_BG,BLUE,11.8)
box(1510,365,170,143,
    'SAGEConv\n128 → 64\nLeakyReLU\nH₃: N × 64',BLUE_BG,BLUE,12.2)
box(1740,365,200,143,
    'Linear 64 → 32\nLeakyReLU\nLinear 32 → 2\nYmain: N × 2',GOLD_BG,GOLD,12.2)
for start,end in ((1170,1230),(1450,1510),(1680,1740)):
    arrow((start,436),(end,436))

# Bypass originates only from the shared N×32 anchor tensor.
text(950,600,'3  Direct anchor path',17,weight='bold',ha='left')
arrow((795,638),(950,710),BLUE)
box(950,652,415,132,
    'Linear 32 → 32  +  LeakyReLU\nN × 32',BLUE_BG,BLUE,14)
arrow((1365,718),(1435,718),BLUE)
box(1435,652,505,132,
    'Linear 32 → 2\nFinal weight and bias initialized to zero\nYanchor: N × 2',GOLD_BG,GOLD,14)

# Addition combines two two-dimensional predictions.
text(2207,340,'4  Coordinate output',17,weight='bold')
ax.add_patch(Circle((2070,575),25,facecolor=GOLD_BG,edgecolor=GOLD,lw=1.4,zorder=2))
text(2070,575,'+',24)
arrow((1940,436),(2047,558),BLUE)
arrow((1940,718),(2047,592),BLUE)
box(2180,525,305,100,'Predicted coordinates\n' + r'$\hat X: N\times 2$',GOLD_BG,GOLD,17)
arrow((2095,575),(2180,575),GOLD)
text(2332,660,r'$\hat X=Y_{\mathrm{main}}+Y_{\mathrm{anchor}}$',14)

fig.subplots_adjust(left=0,right=1,top=1,bottom=0)
for ext in ('svg','png','pdf'):
    fig.savefig(OUT / f'GeoAnD_architecture_v2.{ext}',dpi=180,facecolor='white')
plt.close(fig)
