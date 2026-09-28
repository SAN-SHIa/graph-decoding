# 纯位置MLP接入原始dG任务

状态：代码集成；未启动数据集对比实验，等待用户确认。

- 新模型：`src/utils/model.py::PositionMLP`，`model.architecture: position_mlp`。
- 网络：min(500,N) → 32 → LeakyReLU → 32 → LeakyReLU → 2。
- 输入：从当前图的edge_index计算无权、无向最短路跳数；随机地标、log1p、全图逐列z-score与下游位置特征处理一致。
- 不读取边的真实长度，不把坐标或欧氏距离矩阵传入特征提取。KNN/ε-ball图本身仍由原始流程根据真实坐标构造。
- 训练：从头初始化，非零末层，原训练节点坐标监督的dG；无边BCE、无游走目标、无游走头、无类别标签、无下游权重迁移。
- 原legacy/uniform模型及其默认选择不变。无图卷积，指标中的num_layers=0；MLP本身有3个Linear。
- 地标少于500的原因只能是N<500。地标编号和列归一化统计写入每图training_*.json。
- 图不连通时显式报错；不静默删除节点、不用真实距离填补，也不修改图结构。跨分量策略应在正式实验前另行确认。
- 保存training_*.csv、*.pt、*.npz、*.json：损失轨迹、权重、位置特征、地标、原始/对齐重建、训练索引和预处理信息。
- 无缩放图；跳过旧的GraphSAGE标签可视化，重建坐标保存在NPZ以供后续正确标注绘图。
- 评估沿用原始脚本的正交对齐和dG_all/train/test，不把下游分类优势当作几何恢复优势。

待确认的运行入口（本次未执行）：

```bash
.venv/bin/python -B src/main.py --config configs/position_mlp.yaml --no-viz
```

建议后续对比：PositionMLP vs configs/depth_dropout.yaml 的三层Uniform模型，
同数据、同种子、同图和训练划分、同dG损失、相同训练预算。数据集列表、种子及100/200轮预算需用户确认后再运行。
