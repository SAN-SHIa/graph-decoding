# 固定合成图的监督目标对照

检验：在相同合成图、相同模型初始化、相同输入和训练预算下，把真实坐标 dG 监督换成边重构监督，是否改变 ours 相对 GraphSAGE / GAT 的几何恢复表现。

本目录独立保存实验代码、图、划分、权重、原始表示和报告。只读复用 `downstream_task/models.py` 和 `src/utils/datasets.py`；运行时把依赖和本目录 Python 文件一并快照并记录 SHA256，不修改原实验。

## 固定设置

| 项目 | 设置 |
|---|---|
| 数据 | Moon、Circles、SCurve2D，各5000节点；数据种子0 |
| 图 | KNN（K=900，取无向并集）；ε-ball（正距离5%分位数×2.7） |
| 划分 | 固定种子0，70%坐标监督训练节点，30%坐标测试节点 |
| 运行种子 | 0、1、2，仅改变模型/采样/dropout；图与划分不变 |
| 模型 | ours、GraphSAGE、GAT；输出均为2维 |
| 输入 | 整数平均度、节点总数；中心性、度数、聚类系数三个标准化统计量 |
| 结构 | 128/128/64三层，64→32→2输出头，前两层dropout=0.3 |
| 优化器 | Adam，lr=0.002，weight_decay=0，梯度范数裁剪1 |
| 预算 | 100轮，每轮完整图前向、一次更新；最终eval模式输出 |
| 检查点 | 固定最后一轮，不用测试指标或类别选模型 |

跨模型获得相同的五个信息字段，ours将后三个用于缩放，基线拼接输入；参数量不完全相同。对同一个模型只替换监督目标，初始state哈希必须相同。每个分支重置相同PyTorch种子，负采样使用独立NumPy RNG，不扰动dropout随机流。

一共3数据集×2图×3种子×3模型×2监督=108组。

## 两种监督

- `dg`：只将训练节点的ID和真实二维坐标送入损失。使用原生 `min_Q mean ||XQ-Z||²`，Q为正交矩阵（允许反射、不允许平移/缩放）。最优对齐矩阵在反传时固定；测试验证其损失值与非退化情况下的梯度和原实现一致，避免SVD奇异向量求导的数值问题。
- `edge`：训练函数不接收任何坐标或划分。每轮最多50000条正边及等量非边，使用 `sigmoid(z_i·z_j)` 和正负各占一半的BCE。负边排除所有真实边和自环，允许重复采到同一非边。

两分支均使用完整图做消息传播。构图本身使用全部坐标，是合成恢复实验的已知生成过程；测试只隐藏坐标监督，不隐藏节点或边。类别标签完全不参与。本实验不是链接预测或节点分类实验。

## 指标与对齐

主指标为 `test_rigid_mse`：仅在训练节点拟合正交旋转/反射，然后应用到测试节点，报告每节点二维平方误差。

补充 `test_similarity_nmse`：仅在训练节点拟合平移、正交变换和统一尺度，再评估测试节点；除以测试坐标的总方差，约1对应常数预测、0为理想恢复。该指标用于区分“形状丢失”与“输出尺度/原点不同”，不是重新训练GNN、不是非线性解码器。刚性和相似变换两套结果同时报告，不挑更有利的一套。

同时保存训练误差、独立对齐的 `test_dg`、全节点 `all_dg` 以及用训练坐标均值预测的常数基线。独立测试对齐dG只用于对照原定义，主评价对齐不使用测试坐标。不同数据集坐标尺度不同，原始MSE不直接横向平均。边BCE与坐标dG损失数值也不可直接比较。

## 与旧实验的边界

本实验是受控机制验证，不承诺重现旧脚本每个数字。为与下游模型保持一致，所有方法统一使用无向图和相同结构特征；KNN原脚本的有向消息传播、地标输入等差异被消除。原始坐标不做中心化或尺度标准化。图中心性、聚类系数在全图计算，不使用坐标标签拟合输入。

## 运行

在项目根目录执行，复用已有 `.venv`：

```bash
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python geometry_task/test_protocol.py

# GPU上完整运行（默认物理GPU 3，可用GEOMETRY_GPU覆盖）
bash geometry_task/run_cuda.sh --output geometry_task/outputs/verification_cuda

# 同配置恢复，完成的组不会重训；修改过Python源码或关键参数时拒绝恢复
bash geometry_task/run_cuda.sh --output geometry_task/outputs/verification_cuda --resume

# CPU小规模流水线检查；与正式实验分开保存
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python geometry_task/run.py --datasets moon --graphs knn eball --n 100 --k 12 --seeds 0 --epochs 3 --output geometry_task/outputs/smoke

# 从已有JSON重建报告，不训练
.venv/bin/python geometry_task/report.py geometry_task/outputs/verification_cuda
```

输出包括：`REPORT.md`、`summary.csv`、`paired_comparisons.csv`、比较图PNG/PDF、种子0测试节点重构图、每组权重/表示/逐轮损失、每张图的数据和划分、代码快照、环境和失败清单。运行中的完成数查看 `progress.json`；`completion.json` 只在全流程结束后写入。

GPU脚本启用 `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`，避免稠密GAT图的显存碎片。正式批次首次运行遇到的两次GAT显存错误保存在 `first_attempt_failures.json`；修复仅改变显存分配器，已完成结果保留，失败组由恢复运行补齐，过程记录见 `runtime_notes.json`。`failures.json` 表示最近一次执行的失败清单。

判读时分别查看每张图、每种监督下ours与基线的配对误差差值。如果dG监督下领先而edge监督下优势缩小，才支持“目标变化影响相对表现”；若dG下本来没有领先，就不能据该组宣称原优势被边重构消除。固定划分的3个种子只是初步证据。
