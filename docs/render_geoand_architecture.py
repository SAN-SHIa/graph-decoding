"""Render the GeoAnD name and the exact 2-D src encoder architecture."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch


OUT = Path(__file__).resolve().parent
INK = "#192c42"
GRAY = "#596b7d"
BLUE = "#edf7ff"
BLUE_LINE = "#3d93cb"
ROSE = "#fff0f6"
ROSE_LINE = "#e66d9d"
GOLD = "#fff7e1"
GOLD_LINE = "#e7a93e"

fig, ax = plt.subplots(figsize=(24, 7.0), facecolor="white")
ax.set(xlim=(0, 220), ylim=(12, 76))
ax.axis("off")


def panel(x, y, w, h, title, fill, edge):
    ax.add_patch(FancyBboxPatch((x, y), w, h,
                                boxstyle="round,pad=0.03,rounding_size=1.2",
                                facecolor=fill, edgecolor=edge, linewidth=1.1,
                                linestyle=(0, (4, 3)), zorder=0))
    ax.text(x + 2, y + h - 2.6, title, ha="left", va="top", fontsize=15,
            fontweight="bold", color=INK, zorder=3)


def box(x, y, w, h, text, fill, edge, fs=11.5, weight="normal"):
    ax.add_patch(FancyBboxPatch((x, y), w, h,
                                boxstyle="round,pad=0.03,rounding_size=1.0",
                                facecolor=fill, edgecolor=edge, linewidth=1.25, zorder=2))
    ax.text(x + w/2, y + h/2, text, ha="center", va="center", fontsize=fs,
            fontweight=weight, color=INK, linespacing=1.35, zorder=3)


def arrow(a, b, color=GRAY, lw=1.5):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=13,
                                 linewidth=lw, color=color, zorder=4))


def txt(x, y, text, fs=10.5, color=GRAY, weight="normal"):
    ax.text(x, y, text, ha="center", va="center", fontsize=fs,
            color=color, fontweight=weight, zorder=4)


ax.text(110, 72.7, "GeoAnD", ha="center", va="center", fontsize=29,
        fontweight="bold", color=INK)
ax.text(110, 68.5, "Structural Anchors and Local Density Cues",
        ha="center", va="center", fontsize=17, color=GRAY)

# A single graph supplies both topology-derived streams.
panel(2, 14, 19, 50, "Input graph", "#fcfdff", "#a8b4bf")
nodes = [(5.5, 37), (9, 47), (14, 48), (18, 39), (13, 32), (7, 26)]
edges = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 0), (0, 3), (1, 4)]
for u, v in edges:
    ax.plot([nodes[u][0], nodes[v][0]], [nodes[u][1], nodes[v][1]],
            color="#9aaab7", lw=1.15, zorder=1)
for i, (x, y) in enumerate(nodes):
    ax.add_patch(Circle((x, y), 0.83, facecolor=GOLD if i in (1, 4) else "white",
                        edgecolor=GOLD_LINE if i in (1, 4) else INK,
                        lw=1.15, zorder=2))
txt(11.5, 57, r"$G=(V,E)$", 14, INK)
txt(11.5, 20.5, r"$|V|=N$", 12, INK)

# D stream: the 3 structural values and 2 global counts are parallel fields.
panel(24, 43, 55, 21, "D  ·  Local Density Cues", "#fff6fa", ROSE_LINE)
box(27, 47, 49, 11,
    "3 structural cues: centrality · degree · clustering\n"
    "2 global counts: log1p(mean degree, N)\n"
    r"$F=[B_{2},C_{3}]\in\mathbb{R}^{N\times5}$",
    "white", ROSE_LINE, fs=10.8)
arrow((21, 53.5), (27, 53.5), ROSE_LINE)

# A stream: topology-derived anchor distances and one shared projection.
panel(24, 14, 55, 26, "A  ·  Structural Anchors", "#f5fbff", BLUE_LINE)
box(27, 20, 16, 12,
    "500 sampled\nlandmarks\nhops: $N\\times500$", BLUE, BLUE_LINE, fs=10.7)
box(46, 20, 13, 12,
    "log1p\ncolumn\nz-score", BLUE, BLUE_LINE, fs=11)
box(62, 20, 14, 12,
    "Linear\n500 $\\to$ 32\nLeakyReLU", GOLD, GOLD_LINE, fs=10.9)
arrow((21, 26), (27, 26), BLUE_LINE)
arrow((43, 26), (46, 26), BLUE_LINE)
arrow((59, 26), (62, 26), BLUE_LINE)
txt(70, 17.3, r"shared $H_A\in\mathbb{R}^{N\times32}$", 9.4, BLUE_LINE)

# Main route: two density gates are named inside the corresponding SAGE blocks.
panel(82, 43, 94, 21, "Fusion and GraphSAGE main branch", "#f6fbff", BLUE_LINE)
box(85, 47, 11, 11, "concat\n5 + 32\n= 37", BLUE, BLUE_LINE, fs=10.8, weight="bold")
box(99, 46, 21, 13,
    "SAGEConv 37 $\\to$ 128\n"
    "$\\times[1+g_1(C)]$\n"
    "LeakyReLU · Dropout .3", BLUE, BLUE_LINE, fs=9.8)
box(122, 46, 21, 13,
    "SAGEConv 128 $\\to$ 128\n"
    "$\\times[1+g_2(C)]$\n"
    "LeakyReLU · Dropout .3", BLUE, BLUE_LINE, fs=9.8)
box(145, 46, 13, 13,
    "SAGEConv\n128 $\\to$ 64\nLeakyReLU", BLUE, BLUE_LINE, fs=10.2)
box(160, 46, 13, 13,
    "Linear 64 $\\to$ 32\nLeakyReLU\nLinear 32 $\\to$ 2", GOLD, GOLD_LINE, fs=9.5)
for left, right in ((96, 99), (120, 122), (143, 145), (158, 160)):
    arrow((left, 52.5), (right, 52.5))
txt(129, 44.2, r"$g_1,g_2:\;\mathrm{Linear}(C:3\to128)$  (independent)", 9.5, BLUE_LINE)
arrow((76, 52.5), (85, 52.5), ROSE_LINE)
arrow((76, 26), (85, 47), BLUE_LINE)

# The same projected anchor vector also reaches a pointwise position head.
panel(82, 14, 94, 26, "Direct anchor path", "#fff6fa", ROSE_LINE)
box(99, 20, 34, 12,
    "Linear 32 $\\to$ 32   ·   LeakyReLU", ROSE, ROSE_LINE, fs=11.1)
box(137, 20, 24, 12,
    "Linear 32 $\\to$ 2\nzero-initialized", ROSE, ROSE_LINE, fs=11)
arrow((76, 26), (99, 26), BLUE_LINE)
arrow((133, 26), (137, 26), ROSE_LINE)
txt(169, 26, r"$Y_A:N\times2$", 10.7, ROSE_LINE)

# Two direct diagonal connectors replace the long orthogonal wire runs.
panel(179, 14, 39, 50, "2-D coordinates", "#fffdf7", GOLD_LINE)
ax.add_patch(Circle((184, 39), 2.4, facecolor=GOLD,
                    edgecolor=GOLD_LINE, lw=1.35, zorder=2))
txt(184, 39, "+", 20, INK)
arrow((173, 52.5), (181.7, 40.3), BLUE_LINE)
arrow((161, 26), (181.7, 37.7), ROSE_LINE)
box(192, 33, 22, 12, r"$\hat X\in\mathbb{R}^{N\times2}$", GOLD, GOLD_LINE, fs=13)
arrow((186.4, 39), (192, 39), GOLD_LINE)
txt(198, 28.5, r"$\hat X=Y_{\rm main}+Y_A$", 10.6, INK)

fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
fig.savefig(OUT / "GeoAnD_architecture.svg", facecolor="white")
fig.savefig(OUT / "GeoAnD_architecture.png", dpi=180, facecolor="white")
plt.close(fig)
