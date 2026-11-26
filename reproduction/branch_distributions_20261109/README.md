# GeoAnD 分支与最终加和分布

最新四列散点总览：`task/geoand/outputs/branch_scatter_with_ground_truth_seed0_20261110/overview_{eball,knn}.pdf`。
从左到右为 Ground Truth / Density branch / Anchor branch / Output。真值直接读取原批次
`shared_data.npz` 的 targets，不再乘旋转矩阵；三个输出沿用已对齐的坐标。
每行四列共用覆盖全部点的轴范围、等比例坐标轴和节点颜色。
生成命令：`.venv/bin/python reproduction/branch_distributions_20261109/scatter.py --include-ground-truth --output task/geoand/outputs/branch_scatter_with_ground_truth_seed0_20261110`。

从核心几何实验保存的权重、输入和图重放推理，提取冻结 BCSkip 的
`output_mlp`（Y_main）和 `position_skip`（Y_anchor）输出。
这是历史 checkpoint 的推理复现，不是重新训练；默认覆盖 10 数据集、E-ball/KNN、seed=0。

## 当前展示

当前绘图脚本统一采用低饱和三色；历史柱状图目录保留其生成时的配色：

- Density branch：灰蓝色 `#71879C`。
- Anchor branch：沙色 `#A79A7F`。
- Final sum：灰紫色 `#8E849D`。

图中文字均为英文，使用 Helvetica Neue Regular。图中没有代码文本；Monaco
设为代码字体及浏览页 code/pre 字体。本机未安装 Monaco，不影响当前图片。

每个面板三组数据共用 40 个等宽 bin；横轴分别为 x、y 或二维向量模长，
纵轴为节点比例。包含全部训练和测试节点，覆盖完整范围，不裁剪离群值。
最终加和先逐节点相加再统计；模长为 `norm(Y_main + Y_anchor)`，不是模长之和。

## 复现与路径

最新结果：`task/geoand/outputs/branch_distributions_contrast_hist_seed0_20261109/`。
复用此前核验的逐节点数值重绘：

```bash
.venv/bin/python -u reproduction/branch_distributions_20261109/run.py \
  --replot-from task/geoand/outputs/branch_distributions_bytedance_seed0_20261109 \
  --output task/geoand/outputs/branch_distributions_contrast_hist_seed0_20261109
```

输出目录必须尚不存在；复跑请更换 `--output`。省略 `--replot-from` 会重新加载原
checkpoint 做推理。支持 `--seed`、`--datasets`、`--bins`；默认原批次为
`task/geoand/outputs/recovery_structural5_lr002_20260920_174242/`。

- `overview_{eball,knn}_{raw,aligned}.{png,pdf}`：10 数据集 x/y 总览。
- `<dataset>_<graph>_<frame>.{png,pdf}`：单数据集 x、y、模长图。
- `*_branches.npz`：逐节点两分支、最终坐标、共享对齐矩阵和训练/测试索引。
- `distribution_stats.csv`：节点分布均值、总体标准差、分位数、RMS。
- `histogram_bins.csv`：精确分箱边界、计数、节点比例；`branch=sum` 为最终加和。
- `audit.csv`、`completion.json`：复现误差、dG 核验、来源与样式信息。
- `index.html`：全部单数据集图的浏览入口。

`raw` 为直接输出；`aligned` 对三组输出应用原恢复图的同一个正交变换，
不分别拟合、不平移、不归一化，保持 Y_main + Y_anchor = X_hat。
统计量按节点计算，不是五种子均值或置信区间。分支幅度不是因果重要性。

20 个条件的原始推理均已核验：float32 分支和与 forward 输出逐元素相等，
重放坐标最大绝对差 3.8147e-6，all/test dG 与历史记录一致。
18/20 个条件的锚点分支向量 RMS 大于主分支；幅度比范围 0.842–8.106。

此前 ByteDance 柱状图和 KDE 版本保留在各自输出目录；本次仅修改展示，沿用相同节点数值。

## 共享变换散点图

入口为 `scatter.py`，产物在 `task/geoand/outputs/branch_scatter_shared_seed0_20261109/`。

```bash
.venv/bin/python -u reproduction/branch_distributions_20261109/scatter.py \
  --output task/geoand/outputs/branch_scatter_shared_seed0_20261109
```

三列依次为 Density branch / Anchor branch / Final sum。三个输出右乘原恢复图的同一个
正交变换矩阵；不独立对齐、不平移、不缩放。每行共用坐标范围、等比例坐标轴，
包含全部节点及原点。标题保留蓝/橙/紫，散点使用共同的 viridis 节点颜色：
按真实 x 坐标的稳定排序着色，同一节点在三个面板颜色一致，颜色不是预测类别。
真实坐标仅用于展示的历史对齐和节点颜色，不涉及重新训练。

输出包含 20 张单条件图及 E-ball/KNN 两张总览，各有 PNG/PDF；`index.html` 提供浏览。
`*_scatter.npz` 保存实际绘制的坐标、共同旋转矩阵、节点色值及轴范围；`audit.csv`
核验变换前后加和关系，以及最终坐标与历史恢复图的一致性（允许 float32 舍入误差）。

## 3D 分层展示

`scatter3d.py` 将上述已对齐二维散点放到 z=0/1/2 三个平面，分别对应
Density branch / Anchor branch / Final sum。x/y 完全不变，z 只是分支类别，
不是模型恢复的空间深度；加和关系仅适用于 x/y。

```bash
.venv/bin/python -u reproduction/branch_distributions_20261109/scatter3d.py \
  --plotly-js /home/lirq/anaconda3/lib/python3.11/site-packages/plotly/package_data/plotly.min.js \
  --output task/geoand/outputs/branch_scatter_3d_seed0_20261109
```

`index.html` 为离线交互入口，可旋转、缩放、切换全部数据集/构图、隐藏分支，
也可切换到共享节点颜色。JS 和 Helvetica Neue 字体与页面放在一起，无需联网。
每个条件另有 PNG/PDF；`*_layers.npz` 保存展示用 xyz，`audit.csv` 核验原 x/y 未变。

上一版外观：`task/geoand/outputs/branch_scatter_3d_refined_seed0_20261109/`。
主分支柔蓝 `#527BB5`，锚点青色 `#3A9D98`，最终输出珊瑚色 `#D97A68`。
使用正交投影（俯角 36°、方位角 −78°）、增加层间显示间距并去除背景网格。
交互页提供分层/俯视/侧视切换。坐标与旧版逐元素一致；仅视角和外观改变。
文字仍为英文、Helvetica Neue Regular；代码字体设置为 Monaco。

## 当前统一命名与 2D Swiss Roll 展示

显示名统一为 Density branch / Anchor branch / Final sum。Density branch 对应原
Main branch，内部数据键 Y_main 和模型结构不变；这一名称不意味着它只使用密度特征。
2D Swiss Roll 是 swissroll2d 的展示名，文件与实验数据集键仍使用 swissroll2d。

最新三层图目录：`task/geoand/outputs/branch_scatter_3d_swissroll_refined_20261109/`。
默认展示 2D Swiss Roll / E-ball / seed 0，交互页面仍可切换全部 20 条件。
按最新要求恢复初版 moon PDF 的透视视角（elev=19、azim=-57，box aspect=1:1:1.2），
散点采用共享 viridis 渐变色，按真实 x 排序，同一节点在三个图层同色。
蓝 #0072B2、橙 #E69F00、紫 #8E44AD 仅用于标题和边框；顶部彩色公式和层间 + / =
强调逐节点 x/y 加和。高度只是类别，不参与向量相加。
英文图文使用 Helvetica Neue Regular；Monaco 用于代码字体设置，图中无代码文本。

最新布局将分支标签移至右侧独立列，以细引线关联图层；移除 z 轴文字刻度。
Density / Anchor / Final 的散点不透明度分别为 0.40 / 0.55 / 1.00，保留共享 viridis 节点渐变色。
交互版将图例放在绘图区右侧，并为色条预留独立空间。

## 最新浅色图层

当前三层图为 `task/geoand/outputs/branch_scatter_3d_pastel_layers_20261109/`。
三层名称统一为 Density branch / Anchor branch / Output；内部 X_hat 等键不变。
底色分别为 #FEB4CD / #94E5FC / #FFEBAE，填充不透明度 0.15；
边框用同色系更高饱和度的 #E36B96 / #39B9DC / #D8AE38。
保留节点 viridis 渐变、底下两层的散点透明度、原视角和右侧独立标签。
