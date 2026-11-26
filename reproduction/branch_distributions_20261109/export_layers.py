"""Export the three showcase layers separately with identical XY scale and view."""
import argparse
import json
import io
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np
from PIL import Image

from scatter3d import COLORS, EDGE_COLORS, TEXT_COLORS, OPACITIES, KEYS, LABELS
from run import ROOT, configure_fonts, digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=ROOT / 'task/geoand/outputs/branch_scatter_3d_pastel_layers_20261109/swissroll2d_eball_layers.npz')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--combined-transparent', action='store_true',
                        help='One transparent PNG, three horizontal layers, no text')
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    configure_fonts()
    with np.load(args.source) as z:
        limits, colors = z['axis_limits'], z['node_color']
        xy = [z[k][:, :2] for k in KEYS]
    np.testing.assert_allclose(xy[0] + xy[1], xy[2], rtol=2e-6, atol=2e-6)
    x0, x1 = limits[0]; y0, y1 = limits[1]
    names = ['density_branch', 'anchor_branch', 'output']
    panels = []
    for i, (points, name, label) in enumerate(zip(xy, names, LABELS)):
        fig = plt.figure(figsize=(8, 5.5))
        ax = fig.add_subplot(111, projection='3d')
        ax.set_proj_type('persp')
        ax.scatter(points[:, 0], points[:, 1], np.zeros(len(points)), s=4,
                   c=colors, cmap='viridis', vmin=0, vmax=1,
                   alpha=OPACITIES[i], linewidths=0, depthshade=False, rasterized=True)
        corners = [(x0,y0,-.015),(x1,y0,-.015),(x1,y1,-.015),(x0,y1,-.015)]
        ax.add_collection3d(Poly3DCollection([corners], facecolors=COLORS[i],
                                           edgecolors='none', alpha=.15))
        ax.plot([x0,x1,x1,x0,x0], [y0,y0,y1,y1,y0], [0]*5,
                color=EDGE_COLORS[i], alpha=.85, linewidth=1.1)
        ax.set_xlim(limits[0]); ax.set_ylim(limits[1]); ax.set_zlim(-.15, .15)
        ax.set_box_aspect((1,1,.16))
        ax.view_init(elev=19, azim=-57)
        ax.set_axis_off()
        if not args.combined_transparent:
            fig.suptitle(label, fontsize=17, color=TEXT_COLORS[i], y=.96)
            fig.text(.5,.89,'2D Swiss Roll | E-ball | seed 0',ha='center',fontsize=11,color='#59616B')
        fig.subplots_adjust(left=.03,right=.94,bottom=.13,top=.87)
        if args.combined_transparent:
            buffer = io.BytesIO()
            fig.savefig(buffer, format='png', dpi=300, transparent=True)
            buffer.seek(0)
            panels.append(Image.open(buffer).convert('RGBA'))
        else:
            for ext in ['png','pdf']:
                fig.savefig(out/f'{name}.{ext}',dpi=220,facecolor='white')
        plt.close(fig)
    if args.combined_transparent:
        # Identical crop on all panels preserves their shared scale and alignment.
        boxes = [im.getchannel('A').getbbox() for im in panels]
        box = (min(b[0] for b in boxes), min(b[1] for b in boxes),
               max(b[2] for b in boxes), max(b[3] for b in boxes))
        panels = [im.crop(box) for im in panels]
        w, h = panels[0].size
        gap, padding = 70, 35
        combined = Image.new('RGBA', (3*w + 2*gap + 2*padding, h + 2*padding), (0,0,0,0))
        for i, im in enumerate(panels):
            combined.alpha_composite(im, (padding + i*(w+gap), padding))
        combined.save(out/'three_layers_transparent.png', dpi=(300,300))
    np.savez_compressed(out/'plotted_data.npz', **dict(zip(KEYS,xy)),
                        node_color=colors,axis_limits=limits)
    (out/'completion.json').write_text(json.dumps(dict(complete=True,source=str(args.source.resolve()),
        source_sha256=digest(args.source),script_sha256=digest(Path(__file__)),
        files=names,labels=LABELS,elevation=19,azimuth=-57,opacities=OPACITIES,
        xy_unchanged=True,axes_visible=False,transparent=args.combined_transparent,
        text_visible=not args.combined_transparent,
        layout='horizontal: density, anchor, output' if args.combined_transparent else 'separate',
        z='Each categorical layer moved to z=0 for separate display',
        font='Helvetica Neue Regular'),indent=2))
    print(out)


if __name__=='__main__':
    main()
