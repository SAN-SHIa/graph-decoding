"""Render an editable, code-accurate BC-skip diagram (no training changes)."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib.font_manager import FontProperties

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "bc_skip_architecture_20260915"
FONT = FontProperties(fname="/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
plt.rcParams["svg.fonttype"] = "none"
fig, ax = plt.subplots(figsize=(16, 22.5))
fig.subplots_adjust(0, 0, 1, 1)
ax.set_xlim(0, 1600)
ax.set_ylim(2250, 0)
ax.axis("off")
fig.patch.set_facecolor("#f8fafc")
INK = "#192c42"
BLUE, ORANGE, PURPLE, GREEN = "#2677a8", "#c87920", "#8655b1", "#278669"


def text(x, y, value, size=16, color=INK, ha="center", weight="normal"):
    value = value.translate(str.maketrans({"₁": "1", "₂": "2", "₃": "3", "ᵤ": "_u", "ᵥ": "_v"}))
    ax.text(x, y, value, ha=ha, va="center", fontsize=size, color=color,
            fontproperties=FONT, weight=weight, linespacing=1.45, zorder=5)


def box(x, y, w, h, title, body, color=BLUE, size=15):
    fill = {BLUE: "#eaf4fb", ORANGE: "#fff3e3", PURPLE: "#f4edfb", GREEN: "#eaf6f1"}.get(color, "white")
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=13",
                              linewidth=1.7, edgecolor=color, facecolor=fill, zorder=2))
    text(x+w/2, y+29, title, size+1, color, weight="bold")
    if body:
        text(x+w/2, y+35+(h-35)/2, body, size)


def arrow(points, color="#75879a", dashed=False):
    for a, b in zip(points[:-2], points[1:-1]):
        ax.plot([a[0], b[0]], [a[1], b[1]], color=color, linewidth=1.8,
                linestyle="--" if dashed else "-", zorder=1)
    ax.add_patch(FancyArrowPatch(points[-2], points[-1], arrowstyle="-|>", mutation_scale=18,
                                linewidth=1.8, color=color, linestyle="--" if dashed else "-", zorder=1))


text(800, 42, "B+C ＋位置直连：从图拓扑到 8 维节点表示", 25, weight="bold")
text(800, 82, "对应 bc_skip_e200｜N = 节点数；N×d = 每个节点有 d 个数｜200 是训练轮数，不是网络宽度", 14)
box(45, 115, 1510, 90, "唯一原始输入：无权无向图 G = (V, E)",
    "Cora 实例：N=2485，E=5069 条无向边；存储 edge_index 为 2×10138。没有真实坐标、原始属性或 ICML 嵌入。")

box(45, 255, 375, 160, "① 全图常数：N×2", "[整数平均度, N]\n分别取 log1p\n每个节点重复同样两个数")
box(460, 255, 495, 160, "② 节点结构统计 S：N×3", "[特征向量中心性, 度数, 聚类系数]\n按既有规则处理并逐列标准化\n同一个 S 也供下面两个缩放分支使用")
box(1005, 255, 550, 160, "③ 地标距离 P：N×500", "随机选择 500 个地标（人为设定数量）\n每个节点到各地标的最短路跳数\nlog1p → 全图逐列标准化（不用标签）")
for xx in (230, 700, 1280):
    arrow([(xx, 205), (xx, 255)], BLUE)

box(400, 470, 555, 95, "五维结构输入 X：N×5", "拼接①与②：2 + 3 = 5")
box(1005, 470, 550, 95, "共享位置投影 Hpos：N×32", "Linear(500→32) → LeakyReLU", ORANGE)
arrow([(230, 415), (230, 446), (570, 446), (570, 470)], BLUE)
arrow([(700, 415), (700, 470)], BLUE)
arrow([(1280, 415), (1280, 470)], BLUE)

box(370, 640, 630, 90, "主分支输入 H0：N×37", "拼接 [X, Hpos]：5 + 32 = 37")
arrow([(680, 565), (680, 640)], BLUE)
arrow([(1280, 565), (1280, 602), (930, 602), (930, 640)], ORANGE)
text(200, 688, "下方所有 S 均为\n上面的同一个 N×3 张量", 14, PURPLE)

box(370, 795, 630, 125, "GraphSAGE₁：37→128", "输出 × g₁ → LeakyReLU → Dropout(0.3)\nH1：N×128", ORANGE)
box(45, 795, 285, 125, "缩放分支 1", "S → Linear(3→128)\ng₁ = 1 + Linear₁(S)\n形状 N×128", PURPLE, 14)
arrow([(685, 730), (685, 795)], ORANGE)
arrow([(330, 858), (370, 858)], PURPLE)

box(370, 985, 630, 125, "GraphSAGE₂：128→128", "输出 × g₂ → LeakyReLU → Dropout(0.3)\nH2：N×128", ORANGE)
box(45, 985, 285, 125, "缩放分支 2", "S → Linear(3→128)\ng₂ = 1 + Linear₂(S)\n形状 N×128", PURPLE, 14)
arrow([(685, 920), (685, 985)], ORANGE)
arrow([(330, 1048), (370, 1048)], PURPLE)

box(370, 1175, 630, 95, "GraphSAGE₃：128→64", "LeakyReLU；H3：N×64；无缩放、无 Dropout", ORANGE, 14)
arrow([(685, 1110), (685, 1175)], ORANGE)
text(178, 1230, "三层都用同一图的边\n聚合邻居（mean）\n节点数 N 始终不变", 14, BLUE)

box(370, 1330, 630, 100, "主分支输出 Zgnn：N×8", "Linear(64→32) → LeakyReLU → Linear(32→8)", ORANGE, 14)
arrow([(685, 1270), (685, 1330)], ORANGE)

box(1090, 795, 465, 180, "位置直连分支", "同一个 Hpos（不是另一份投影）\nLinear(32→32) → LeakyReLU\n→ Linear(32→8)\n不聚合邻居；无 Dropout", ORANGE, 14)
arrow([(1280, 565), (1322, 565), (1322, 795)], ORANGE)
text(1322, 1115, "末层权重、偏置零初始化\n起始 Zskip=0\n随后由训练学习", 15, ORANGE)
box(1090, 1330, 465, 100, "直连输出 Zskip：N×8", "独立位置通路，不经过三层 GraphSAGE", ORANGE, 14)
arrow([(1322, 975), (1070, 975), (1070, 1380), (1090, 1380)], ORANGE)

box(450, 1495, 1060, 100, "最终节点表示：Z = Zgnn + Zskip", "N×8 ＋ N×8 = N×8；逐元素相加，不是拼接成 16 维", GREEN, 16)
arrow([(685, 1430), (685, 1495)], ORANGE)
arrow([(1322, 1430), (1322, 1495)], ORANGE)

text(545, 1670, "训练：只用图结构，两个目标共同更新上面两条分支", 17, weight="bold")
box(45, 1730, 465, 155, "边重构", "正例：真实边；负例：采样非边\nlogit = zᵤ · zᵥ → BCE\n每个节点对得到 1 个分数", GREEN, 14)
box(550, 1730, 510, 155, "多跳游走重构", "正例：2 / 4 / 8 步游走端点\nZ → Linear(8→8，无偏置)\n投影后内积 → BCE（配套负例）", GREEN, 14)
arrow([(680, 1595), (680, 1625), (278, 1625), (278, 1730)], GREEN)
arrow([(810, 1595), (810, 1730)], GREEN)
box(170, 1950, 890, 115, "总损失 ≈ 0.5 × 边BCE ＋ 0.5 × 游走BCE", "Adam，lr=0.002，训练200轮；每轮正对总量 Q=min(50000,E)\n边/游走各约一半，负对同量；没有距离重构或方差正则", GREEN, 14)
arrow([(278, 1885), (278, 1950)], GREEN)
arrow([(805, 1885), (805, 1950)], GREEN)

box(1110, 1730, 445, 335, "训练结束后：冻结 Z", "每个节点保留 8 个数\n\n两套独立的 LR 分类评估：\n① 原表示，固定 C=1\n② 训练集拟合 StandardScaler\n   验证集选 C\n\n类别标签只用于这一评价阶段", BLUE, 14)
arrow([(1400, 1595), (1400, 1730)], BLUE, dashed=True)

text(800, 2130, "蓝色：拓扑数据与预处理    橙色：可学习编码器    紫色：两组独立缩放参数    绿色：表示与训练目标", 14)
text(800, 2180, "500、32、128、64、8 是设定的宽度；各维里的浮点数由计算或训练产生。图距离不是空间距离，8维不是8个类别。", 14)
text(800, 2220, "代码核对：improvements.py / bc_optimization.py｜全图可见的传导式节点分类｜2026-09-15", 12, "#637487")
OUT.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT.with_suffix(".svg"))
fig.savefig(OUT.with_suffix(".png"), dpi=160)
plt.close(fig)
print(OUT.with_suffix(".svg"))
print(OUT.with_suffix(".png"))
