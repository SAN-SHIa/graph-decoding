# 全部13通道结构特征同时输入

协议测试已通过；smoke_v2 的18/18次训练及审计通过，0失败。
正式90次训练已于2026-11-09启动，当前完成量以输出目录的progress.json为准。

三组：原始 EDC；EDC + 10个零列（EDC_zero13）；全部13列（ALL13）。
覆盖 moon/swissroll2d 的 EBALL/KNN，以及 Cora/PubMed，seed0–4，500锚点，
共90次新训练。几何100轮、下游400轮，完整冻结协议见 [PLAN.md](PLAN.md)。

通道顺序：E、Degree、Clustering、H-index、Coreness、PageRank、
Betweenness64、Closeness64、CI1、CI2、Stationary、TriangleCount、CycleRatio。
新增通道同时进入主干和前两层门控；47维主干输入、13维门控输入。
两个13通道组完整初始化相同，全部三组共有权重初始化一致。
13通道模型比原模型增加5120个参数；零填充控制不代表相同有效容量。

在仓库根执行：

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python -B reproduction/local_structure_all_20261109/test_protocol.py
.venv/bin/python -B reproduction/local_structure_all_20261109/run.py \
  --output task/geoand/outputs/local_structure_all_smoke_v2_20261109 \
  --device cuda:2 --smoke --detach
.venv/bin/python -B reproduction/local_structure_all_20261109/run.py \
  --output task/geoand/outputs/local_structure_all_20261109 \
  --device cuda:2 --detach
```

同代码续跑加 `--resume`。`--detach` 写入 launch.json / run.log 后返回。
正式产物位于 `task/geoand/outputs/local_structure_all_20261109/`，
progress.json 每次审计完成后更新；全部完成自动生成 RESULTS.md、
validation_runs.csv、summary_by_condition.csv、aggregate_validation.csv、
aggregate_per_seed.csv、paired_validation.csv 和 completion.json。
完成条件：completed=expected=90，audit_passed=true、failure_count=0、smoke=false。

几何汇总为每seed四条件验证dG的几何均值，下游为Cora/PubMed验证Accuracy算术均值，
再报告跨seed均值及样本标准差。与两种对照的配对变化分别报告，不使用测试分数选组。
每个模型保存权重、预测/表示、训练轨迹，并完成前向及指标重放；下游重放线性探针。

本实验依赖本地历史实验缓存（不属于Git文件）：
`local_structure_round1_20261020`、`local_structure_round2_20261020`，
以及原锚点研究的图/坐标缓存和下游prepared数据。
所有缓存以哈希、图/划分/锚点一致性及原始指标标准化重算检查后复用；模型全部重训。
输入来源、哈希、通道顺序、源码快照随实验保存。

初次smoke的18次训练和逐项重放全部完成，但最终汇总遇到历史同名run.py的导入冲突；
修正为显式文件路径导入后使用新的smoke_v2目录重跑，原失败记录保留。
