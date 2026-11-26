# ALL13 与 GeoAnD(ours)：七数据集验证

已完成70/70次正式训练，0失败，审计通过；14项smoke通过。
结果见 [RESULTS.md](RESULTS.md)。历史seed0/1/2的21份EDC嵌入和预测逐位复现。
五seed测试Accuracy在3/7数据集均值提高，七数据集等权均值增加0.22个百分点；
验证Accuracy均值下降0.32个百分点，各数据集配对95%区间均包含零，不支持统一替换默认模型。

数据集：Cora、CiteSeer、PubMed、Photo、Computers、CS、Physics。
每个数据集对EDC和ALL13各跑seed0–4，共70次正式新训练；固定500锚点、400轮、8维输出。
主报告为五seed验证/测试Accuracy和Macro-F1；另提供seed0/1/2子集与历史七数据集表对照。
完整协议见 [PLAN.md](PLAN.md)。

```bash
# 先准备/核验特征，可按不相交的数据集分批执行
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python -B reproduction/local_structure_all7_20261110/features.py \
  --output task/downstream_task/outputs/local_structure_all7_features_v2_20261110 \
  --datasets Cora CiteSeer PubMed Photo Computers CS Physics
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python -B reproduction/local_structure_all7_20261110/test_protocol.py
.venv/bin/python -B reproduction/local_structure_all7_20261110/run.py \
  --output task/downstream_task/outputs/local_structure_all7_smoke_20261110 \
  --smoke --gpus 0 1 --detach
.venv/bin/python -B reproduction/local_structure_all7_20261110/run.py \
  --output task/downstream_task/outputs/local_structure_all7_20261110 \
  --gpus 0 1 --detach
```

同代码续跑加`--resume`。固定源码、历史数据图/划分、锚点哈希随结果保存。
特征模块的legacy_hcore.py、legacy_metrics.py、metrics.cpp来自已审计的2026-10-20
实验源码快照；Cycle Ratio改用等价的最短路径DAG枚举加速，原实现保存在metrics_legacy.cpp。
encoders.py复用2026-11-09的ALL13实现。
依赖现有prepared图和历史七数据集产物；Cora/PubMed原始指标缓存按哈希核验后复用。
新增五数据集独立计算全部候选；core/triangle/stationary另用独立实现核验。

最终目录：`task/downstream_task/outputs/local_structure_all7_20261110/`。
RESULTS.md含完整比较；summary.csv、per_seed.csv、paired_summary.csv、
three_seed_comparison.csv、historical_replay_comparison.csv保留统计和历史对照。
每个模型包含权重、表示/预测、训练轨迹以及前向和完整探针重放审计。
完成必须满足completion.json completed=expected=70、audit_passed=true、
failure_count=0、smoke=false。14项短训练单独存放，不混入正式统计。
