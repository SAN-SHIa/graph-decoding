# 核心实验：GeoAnD 几何恢复

## Config

- 正式批次：`recovery_structural5_lr002_20260920_174242`；协议：`structural5_lr002_v2`。
- GeoAnD 的内部结果键为 `bc_skip`；比较方法为 `uniform`（Scale-GNN）、`gat`、`proposed`（ICML 2023）、`gin`。
- 有效数据集：moon、circles、spiral、swissroll2d、scurve2d、grid、ring、line、wave、adult；每个数据集使用 E-ball / KNN 两种图、seed 0–4。
- `n=5000`（grid/adult 以实际加载数为准），70% 节点坐标监督；Adam `lr=0.002`，100 epochs；GeoAnD 使用 500 个结构锚点、global_local 输入、3 层 GNN、dropout 0.3，输出二维坐标。
- 评估最终权重并关闭 dropout；指标为 `dG_test`，越低越好，各评估子集独立做正交对齐。
- 批量入口：`task/geoand/scripts/run_recovery_comparison.py`；逐例入口：`task/geoand/compare_recovery.py`。各数据集 K 见批量脚本的 `DATASETS`。
- 单模型配置参考：`configs/bc_skip.yaml`；正式实验配置以批次内 `batch_protocol.json`、`runs/<dataset>-seed<seed>/protocol.json` 和 `source_snapshot/` 为准。

## 结果

下表为 GeoAnD 的 **5 种子测试 dG 均值**；标准差及样本数见 `summary.csv`。

| 数据集 | E-ball | KNN |
|---|---:|---:|
| moon | 0.001406 | 0.002293 |
| circles | 0.000606 | 0.000684 |
| spiral | 0.203423 | 0.290529 |
| swissroll2d | 0.133661 | 0.197486 |
| scurve2d | 0.006890 | 0.008048 |
| grid | 0.000256 | 0.000366 |
| ring | 0.000880 | 0.001322 |
| line | 0.002302 | 0.001222 |
| wave | 0.021998 | 0.021243 |
| adult | 0.002496 | 0.005018 |

GeoAnD 在全部 20 个有效数据集/构图条件下的均值均为本批五方法中最低。原计划含 clusters，共 550 fits；实际 540 完成，clusters 的 GeoAnD 因图不连通有 10 项 unsupported，不应填零。

## 结果路径

以下路径均相对仓库根目录。批次根目录为：
`task/geoand/outputs/recovery_structural5_lr002_20260920_174242/`。

- `comparison.md`：五方法测试 dG 均值表；`summary.csv`：均值、标准差、样本数；`all_metrics.csv`：逐种子指标。
- `runs/<dataset>-seed<seed>/bc_skip/`：模型权重、训练记录及恢复坐标；`aligned_eball.npz` / `aligned_knn.npz` 为对齐结果。
- `reconstruction_comparison/seed0/overview_eball_full.pdf`、`overview_knn_full.pdf`：10 数据集恢复总览；同目录 `index.html` 为图表索引，`metric_verification.csv` 为绘图指标校验记录。
- 图中数值是 **seed=0 单次结果**，不能当作五种子均值。例如 E-ball 的 moon/circles/spiral/swissroll2d/scurve2d 测试 dG 分别约为 0.00120 / 0.000624 / 0.164 / 0.133 / 0.00743。
- 批次配置中的 `graph-decoding/outputs/` 是迁移前的历史路径；当前产物以以上 `task/geoand/outputs/` 路径为准。outputs 被 Git 忽略，需单独保留。

## 分支可视化约定

- 展示名统一为 **Density branch / Anchor branch / Output**；原 Main branch 改称 Density branch，内部 `Y_main` 等键不变。
- 默认 showcase 使用 **2D Swiss Roll**（实验数据集键 `swissroll2d`）的 E-ball、seed=0 结果。
- 图中文字使用英文、Helvetica Neue Regular；代码字体设置为 Monaco。散点采用共享 viridis 渐变色（按真实 x 坐标排序，同一节点三层同色）；图层底色为浅粉 `#FEB4CD`、浅青蓝 `#94E5FC`、浅黄 `#FFEBAE`，内部填充不透明度 0.15，边框采用同色系更高饱和度颜色。保留最初 moon 示例的透视视角（elev=19、azim=-57，box aspect=1:1:1.2）。
- 三层图明确标注 Density branch + Anchor branch = Output；三组 x/y 共用正交变换和尺度，z 仅表示分支类别，不是第三维恢复坐标。
- 最新三层图：`task/geoand/outputs/branch_scatter_3d_pastel_layers_20261109/`；入口：`reproduction/branch_distributions_20261109/scatter3d.py`。

- 三层散点不透明度依次为 Density 0.40、Anchor 0.55、Final 1.00；分支标签置于坐标轴右侧独立区域，避免与坐标轴重叠。
