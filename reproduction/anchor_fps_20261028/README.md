# GeoAnD 随机锚点与FPS比较

已完成 **24/24次正式GPU训练，0失败，审计通过**。结果见[RESULTS.md](RESULTS.md)。
FPS的tuned Accuracy在CiteSeer/PubMed/Photo分别提高2.46/1.13/1.56个百分点，Cora降低0.40个百分点。
这不是普遍改善结论；默认随机锚点策略保持不变，未按测试结果选择各图策略。

[冻结方案](PLAN.md)。在当前GeoAnD下游协议下，仅替换锚点选择：均匀随机无放回 vs 图最短路最远点采样。
四数据集Cora/CiteSeer/PubMed/Photo，每图seed0/1/2，两组各500锚点、8维输出、400轮纯BCE，24次全新训练。
保持同seed初始化、图、划分、预处理、模型及分类探针；FPS初始节点与Random首锚点一致，训练期间固定锚点。
两张GPU各一进程，不改动现有共享训练器或默认配置。

```bash
# 在仓库根运行
.venv/bin/python -B reproduction/anchor_fps_20261028/test_protocol.py
.venv/bin/python -B reproduction/anchor_fps_20261028/run.py \
  --output task/downstream_task/outputs/anchor_fps_20261028 --gpus 1 2 --detach
# 同代码/配置恢复加 --resume；仅刷新报告：
.venv/bin/python -B reproduction/anchor_fps_20261028/run.py \
  --output task/downstream_task/outputs/anchor_fps_20261028 --report-only
```

正式产物位于`task/downstream_task/outputs/anchor_fps_20261028`，包括完整分类表REPORT.md、summary.csv、逐seed per_seed.csv、FPS-minus-Random差paired_deltas.csv、覆盖/成本resources.csv。
权重、原始跳数/位置矩阵、锚点、表示/预测、损失轨迹、源码快照及哈希均保存。
最终完成需completion.json completed=expected=24、failure_count=0、audit_passed=true、smoke=false。
独立审计从图重算最短路及FPS贪心过程、重放24权重前向与48探针，并校验同seed初始化。

实施验证：5/5科学协议测试通过；Cora seed0、32锚点、2轮smoke的2/2结果已通过全套审计。smoke不进入正式表。
固定标签划分三seed，不能声称统计显著性；FPS覆盖改善并不保证分类改善。
