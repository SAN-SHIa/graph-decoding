# 流形恢复：随机锚点与FPS

已完成 **120次有效GPU训练 + 12项断连不支持，0失败，审计通过**。
[最终结果、相对变化及完整表](RESULTS.md)。FPS在20条件中11个测试dG更低，等权几何平均误差相对降低2.45%，不支持普遍优势。
118项保留自本请求首轮（修正后输入逐元素一致），2项修正后补训；全部120权重、原始跳数和dG均独立重放通过。

独立比较500个随机锚点与500个FPS锚点，对同一GeoAnD进行坐标监督训练。模型输出2维坐标，100轮Adam=.002，损失为训练坐标上的dG。
这不是下游8维边BCE+逻辑回归实验。采用现有锚点实验缓存的同一图、字段、目标和60/10/30划分。

请求11数据集×KNN/EBALL×3seed×2策略=132项；断连clusters预计12项明确不支持，其余120项均为本轮重新训练，不复用旧模型。
随机与FPS初始锚点相同；共有初始化、训练种子和参数量一致；仅改变锚点选择及距离列。不按测试选点或选策略。

```bash
# 在仓库根执行
.venv/bin/python -B reproduction/anchor_fps_geometry_20261028/test_protocol.py
.venv/bin/python -B reproduction/anchor_fps_geometry_20261028/run.py \
  --output task/geoand/outputs/anchor_fps_geometry_v2_20261028 --gpus 1 2 --detach
# 同源配置续跑加 --resume；刷新报告：
.venv/bin/python -B reproduction/anchor_fps_geometry_20261028/run.py \
  --output task/geoand/outputs/anchor_fps_geometry_v2_20261028 --report-only
```

协议见[PLAN.md](PLAN.md)。正式结果目录 `task/geoand/outputs/anchor_fps_geometry_v2_20261028/`：
REPORT.md、per_seed.csv、summary.csv、paired_deltas.csv、aggregate.json、completion.json、audit.json。
保留每项锚点/原始跳数/标准化输入、权重、坐标预测、训练轨迹、初始化哈希、源码快照与原输入文件SHA256。
训练使用GPU；图距离由精确CSR BFS计算，用SciPy独立核对。需要g++17编译数值辅助程序。
统计含历史split独立对齐dG和只在训练节点拟合旋转后的测试误差，两种定义分开报告。

完成须completed+unsupported=expected、failure_count=0、audit_passed=true、smoke=false。所有失败均保留并解释；断连不能填零。

初轮118项完成，swissroll2d seed0 KNN的两项在输入一致性检查时中止。v2显式保留旧实现的Fortran标准化归约顺序，修正约1e-9舍入差。
`adopt_completed.py`逐项核验旧产物哈希与v2规范输入，118项全部逐元素一致后保留并记录来源；仅补跑缺失两项，最终全量重放审计。
原始失败批次和smoke均保留，不混入最终统计。复现时可直接从空目录全训；本次已有目录续跑必须加--resume。
