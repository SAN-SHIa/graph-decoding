"""Render the downstream bc_skip_e200 architecture with exact tensor widths."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Circle


OUT = Path(__file__).resolve().parent
BLUE = "#e9f5ff"
BLUE_EDGE = "#438fc6"
PINK = "#fff0f5"
PINK_EDGE = "#e773a2"
AMBER = "#fff6dc"
AMBER_EDGE = "#e7a83d"
INK = "#18304a"
MUTED = "#596c80"

fig, ax = plt.subplots(figsize=(24, 11.8), facecolor="white")
ax.set_xlim(0, 220)
ax.set_ylim(0, 108)
ax.axis("off")


def box(x, y, w, h, label, *, fc="white", ec=BLUE_EDGE, fs=12, weight="normal",
        style="round,pad=0.025,rounding_size=1.2", lw=1.3, color=INK):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=style, facecolor=fc,
                                edgecolor=ec, linewidth=lw, zorder=2))
    ax.text(x + w / 2, y + h / 2, label, ha="center", va="center",
            fontsize=fs, color=color, fontweight=weight, linespacing=1.35, zorder=3)


def group(x, y, w, h, title, *, fc, ec):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.025,rounding_size=1.3",
                                facecolor=fc, edgecolor=ec, linewidth=1.1,
                                linestyle=(0, (4, 3)), zorder=0))
    ax.text(x + 2, y + h - 3.2, title, ha="left", va="top", fontsize=15,
            fontweight="bold", color=INK, zorder=1)


def arrow(points, *, color=MUTED, lw=1.35, head=True, z=1):
    for a, b in zip(points, points[1:]):
        ax.plot([a[0], b[0]], [a[1], b[1]], color=color, lw=lw, zorder=z)
    if head:
        a, b = points[-2], points[-1]
        ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=12,
                                     linewidth=lw, color=color, zorder=z + 0.1))


def label(x, y, txt, fs=11, *, color=MUTED, ha="center", weight="normal"):
    ax.text(x, y, txt, fontsize=fs, color=color, ha=ha, va="center",
            fontweight=weight, zorder=4)


ax.text(110, 104, r"$\bf{bc\_skip}$  |  8-D node embedding architecture",
        ha="center", va="center", fontsize=24, color=INK)
label(110, 99.8, "Downstream bc_skip_e200: one shared landmark projection, two output branches", 12)

# Inputs and feature preparation.
group(2, 35, 40, 60, "Graph-only inputs", fc="#fcfdff", ec="#9aabba")
box(5, 83, 34, 7, r"Graph $G=(V,E)$,  $|V|=N$", fc="white", ec="#9aabba", fs=12)
box(5, 68, 15, 11, "global 2\n[mean degree, N]", fc=BLUE, fs=10.5)
box(23, 68, 16, 11, "structural 3\n[centrality, degree,\nclustering]", fc=BLUE, fs=9.7)
label(12.5, 65.5, "log1p", 10)
label(31, 65.5, "z-score statistics", 9.8)
box(6, 47, 32, 13, "500 landmarks\nunweighted hop distance\nlog1p + column z-score", fc=PINK, ec=PINK_EDGE, fs=11)
label(22, 43.3, r"$P\in\mathbb{R}^{N\times500}$", 12, color=PINK_EDGE)

# Shared projection and direct skip branch.
group(44, 35, 23, 60, "Shared position", fc="#fffdfa", ec=AMBER_EDGE)
box(47, 56, 17, 14, "Linear\n500 $\to$ 32\nLeakyReLU", fc=AMBER, ec=AMBER_EDGE, fs=12)
box(49, 43, 13, 7, r"$H_p: N\times32$", fc="white", ec=AMBER_EDGE, fs=11)
arrow([(38, 53.5), (44, 53.5), (44, 63), (47, 63)], color=PINK_EDGE)
arrow([(55.5, 56), (55.5, 50)])

# Main branch and its precise structural gates.
group(69, 55, 122, 40, "Main GraphSAGE branch", fc="#f6fbff", ec=BLUE_EDGE)
box(71, 65, 14, 11, "concat\n5 + 32 = 37", fc=BLUE, fs=11.5, weight="bold")
box(88, 62.5, 28, 16, "SAGEConv 37 $\to$ 128\n$\times(1+g_1)$\nLeakyReLU; Dropout 0.3", fc=BLUE, fs=11)
box(118, 62.5, 28, 16, "SAGEConv 128 $\to$ 128\n$\times(1+g_2)$\nLeakyReLU; Dropout 0.3", fc=BLUE, fs=11)
box(148, 62.5, 18, 16, "SAGEConv\n128 $\to$ 64\nLeakyReLU", fc=BLUE, fs=11)
box(168, 62.5, 20, 16, "Linear 64 $\to$ 32\nLeakyReLU\nLinear 32 $\to$ 8", fc=AMBER, ec=AMBER_EDGE, fs=10.7)
box(88, 83, 28, 7, r"$g_1=\mathrm{Linear}(3\to128)$", fc="white", fs=11)
box(118, 83, 28, 7, r"$g_2=\mathrm{Linear}(3\to128)$", fc="white", fs=11)
arrow([(85, 70.5), (88, 70.5)])
arrow([(116, 70.5), (118, 70.5)])
arrow([(146, 70.5), (148, 70.5)])
arrow([(166, 70.5), (168, 70.5)])
arrow([(116, 86.5), (116, 80), (102, 80), (102, 78.5)], color=BLUE_EDGE, lw=1.1)
arrow([(132, 83), (132, 78.5)], color=BLUE_EDGE, lw=1.1)
label(179, 59.3, r"$Z_{\mathrm{main}}\in\mathbb{R}^{N\times8}$", 12, color=BLUE_EDGE)

# Input arrows are routed explicitly: N×5 -> concat; structural 3 -> each gate.
arrow([(20, 73.5), (21.5, 73.5), (21.5, 62.5), (42.5, 62.5)], head=False)
arrow([(39, 73.5), (42.5, 73.5), (42.5, 62.5), (42.5, 62.5)], head=False)
ax.add_patch(Circle((42.5, 62.5), 0.55, facecolor=INK, edgecolor="none", zorder=4))
arrow([(42.5, 62.5), (42.5, 71), (71, 71)])
label(43, 75.5, r"$F\in\mathbb{R}^{N\times5}$", 10.5, ha="left")
arrow([(62, 46.5), (67.5, 46.5), (67.5, 67), (71, 67)], color=AMBER_EDGE)
arrow([(39, 76.5), (43, 76.5), (43, 96), (102, 96), (102, 90)], color=BLUE_EDGE, lw=1.1)
arrow([(39, 76.5), (41, 76.5), (41, 97.5), (132, 97.5), (132, 90)], color=BLUE_EDGE, lw=1.1)

# Position skip. Both branch arrows originate at the same H_p box.
group(69, 35, 122, 17, "Position skip branch", fc="#fff7fa", ec=PINK_EDGE)
box(91, 38, 33, 9, "Linear 32 $\to$ 32  +  LeakyReLU", fc=PINK, ec=PINK_EDGE, fs=11)
box(129, 38, 26, 9, "Linear 32 $\to$ 8\nzero-initialized", fc=PINK, ec=PINK_EDGE, fs=11)
arrow([(62, 46.5), (91, 42.5)], color=PINK_EDGE)
arrow([(124, 42.5), (129, 42.5)], color=PINK_EDGE)
label(169, 42.5, r"$Z_{\mathrm{skip}}\in\mathbb{R}^{N\times8}$", 12, color=PINK_EDGE)

# Sum and output.
group(193, 35, 25, 60, "Combine", fc="#fffdf7", ec=AMBER_EDGE)
ax.add_patch(Circle((199, 69), 3.0, facecolor=AMBER, edgecolor=AMBER_EDGE, lw=1.4, zorder=3))
label(199, 69, "+", 22, color=INK)
arrow([(188, 70.5), (195.9, 70.5), (195.9, 69)], color=BLUE_EDGE)
arrow([(155, 42.5), (199, 42.5), (199, 66)], color=PINK_EDGE)
box(205, 60, 11, 17, "$Z$\n$N\\times8$", fc=AMBER, ec=AMBER_EDGE, fs=15, weight="bold")
arrow([(202, 69), (205, 69)])
label(205.5, 55, r"$Z=Z_{\mathrm{main}}+Z_{\mathrm{skip}}$", 11.8, color=INK)

# Objective strip: the node embedding is trained with edge and walk pair losses.
group(2, 2, 216, 29, "Training objective (bc_skip_e200)", fc="#fcfdff", ec="#a8b4c3")
box(6, 6, 57, 16,
    "Edge pairs: positive / negative\n"
    r"$\ell_{ij}=z_i^\top z_j$  (8-D dot product)" "\n"
    r"$\mathcal{L}_{edge}=\mathrm{BCEWithLogits}(\ell)$",
    fc=BLUE, fs=11)
box(67, 6, 69, 16,
    "Walk pairs: lengths 2, 4, 8\n"
    r"$W\in\mathbb{R}^{8\times8}$,  $u_i=Wz_i$" "\n"
    r"$\ell^{walk}_{ij}=u_i^\top u_j$;  $\mathcal{L}_{walk}=\mathrm{BCEWithLogits}(\ell^{walk})$",
    fc=PINK, ec=PINK_EDGE, fs=10.7)
box(140, 6, 74, 16,
    r"$\mathcal{L}=(Q_e\mathcal{L}_{edge}+Q_w\mathcal{L}_{walk})/(Q_e+Q_w)$" "\n"
    r"$Q=Q_e+Q_w=\min(50{,}000,|E_{undir}|)$" "\n"
    "Adam · 200 epochs · no node labels in encoder training",
    fc=AMBER, ec=AMBER_EDGE, fs=10.5)
arrow([(210.5, 60), (210.5, 29), (35, 29), (35, 22)], color=MUTED, lw=1.1)
arrow([(105, 29), (105, 22)], color=MUTED, lw=1.1)

fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
fig.savefig(OUT / "bc_skip_architecture_20260922.svg", facecolor="white")
fig.savefig(OUT / "bc_skip_architecture_20260922.png", dpi=180, facecolor="white")
plt.close(fig)
