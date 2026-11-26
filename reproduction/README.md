# 两个核心实验的复现

本目录是 geo-and 仓库重构（2026-09-28，`src/` → `geoand/` 包）后的复现层：定义两个核心实验的验收标准、产物核验与重训入口。参考数值冻结在 `reference_audit_20260928/REPORT.md`（节点分类 Macro-F1 与 Accuracy 两张表）与几何 dG 表（见下文来源）。

## 锚点数量实验（2026-10-20）

锚点实验作为独立复现流程，默认模型配置仍使用 500 个锚点。当前比较 21 条数量规则，
每条使用 seed 0–4，包括接近 N 与全节点 N 的预算。训练与分析入口见
[`anchor_high_budget_20261019/README.md`](anchor_high_budget_20261019/README.md)。

最新版五页图集使用线性几何预算横轴和原始验证 dG（×10⁻³）；Cora、CiteSeer、PubMed、Photo
分别作图。规则与 Pareto 前沿均按验证结果比较。训练产物与图集保存在被 Git 忽略的 outputs
目录中；源码提交不包含这些数据，重新分析需要另行保留对应实验产物。

`anchor_arena13_20261019/render.py` 仍是当前共用绘图实现。`anchor_power13_20261019/`
保留五 seed 分析所需的旧汇总/绘图依赖；`anchor_seed5_20261019/` 负责补充与核验 seed 3–4。
这些目录并不是三套重复的正式训练。

**注意**：重构只做了文件移动与导入机制替换，未改动任何训练逻辑、超参与协议行为；历史批次自带 `source_snapshot/`，其复跑不受重构影响。

## 全结构指标拼接实验（2026-11-09）

新增 ALL13 组，同时向主干和门控输入全部13个结构指标通道；与原始 EDC、
EDC 加10个零列的同维模型配对比较。六个条件、五个 seed、固定500锚点，
共90次新训练。方案、运行入口和产物说明见
[`local_structure_all_20261109/README.md`](local_structure_all_20261109/README.md)。

七数据集扩展（2026-11-10）：ALL13 与 GeoAnD(ours)/EDC 分别重训 seed0–4，
共70次训练；比较验证/测试 Accuracy、Macro-F1，并附 seed0/1/2 与历史七数据集表对照。
入口见 [`local_structure_all7_20261110/README.md`](local_structure_all7_20261110/README.md)。

## 已有产物核验（无需 GPU）

`audit_reference.py` 从原始保存坐标重算 1,080 个 all/test dG，从 120 份保存预测重算分类指标，输出应与参考表一致。这是产物核验，不是重新训练。

```bash
# 在仓库根目录执行
.venv/bin/python -B reproduction/audit_reference.py --output reproduction/new_audit
```

输出目录必须不存在。历史结果不会被改写。默认几何来源 `task/geoand/outputs/recovery_structural5_lr002_20260920_174242`，默认分类来源 `task/downstream_task/outputs/pgnn_bce400_20260920`。

## 实验一：几何恢复

入口：`task/geoand/scripts/run_recovery_comparison.py`，协议 `structural5_lr002_v2`。

- 11 数据集（moon, circles, spiral, swissroll2d, scurve2d, clusters, grid, ring, line, wave, adult），种子 0–4，E-ball/KNN，Uniform/BCSkip/GAT/Proposed/GIN；逐例入口 `python -m geoand.compare_recovery`。
- n=5000（grid/adult 以实际加载数为准），70% 节点坐标监督，Adam lr=0.002，100 轮。
- 每组共享目标、图、划分；只用训练节点坐标计算训练损失。测试 dG 独立做正交对齐。
- 预期 550 项：历史结果 540 成功，10 项 clusters/BCSkip 因图不连通不支持，不应填零。
- 参考四张 PDF 是 seed0 的 10 数据集总览（绘图默认排除 clusters）；shared/full 是两种视图，不是两套实验。
- 参考数值：`task/geoand/outputs/recovery_structural5_lr002_20260920_174242/comparison.md`（dG_test 均值表；bc_skip 在全部 20 个可比条件最低）。

## 实验二：节点分类

七数据集扩展（2026-11-03）：在下述冻结协议上新增 Amazon Computers、Coauthor CS、
Coauthor Physics，完整比较同十种方法。运行和审计入口见
[`downstream_extension_20261103/README.md`](downstream_extension_20261103/README.md)。
原四数据集引用已核验历史产物，新增三数据集各跑种子0/1/2，共90项。

四数据集 Cora/CiteSeer/PubMed/Photo，最大连通分量，split_seed=0，种子 0/1/2。编码器不使用原始节点属性或类别标签。固定 Adam lr=0.004、400 轮、边/非边 1:1 的内积 BCE；无随机游走损失。GeoAnD 另有 500 地标位置特征，因此不属于相同输入的架构消融。

冻结表示后，仅训练节点拟合 StandardScaler；验证集从 C=0.01/0.1/1/10/100 选择逻辑回归 C，同分取较小 C；测试集只用于最终评估。

| 展示名称 | 结果键 |
|---|---|
| GCN/GAT/GIN/GraphSAGE/PNA | gcn_e400 / gat_e400 / gin_e400 / sage_e400 / pna_e400 |
| PGNN | pgnn_native_edge_e400 |
| ICML 2023 | icml2023 |
| ours(pre v1) | ours_e400 |
| ours(pre v2) | ours_uniform3_e400 |
| GeoAnD(ours) | edge_lr004_e400 |

PGNN 使用原生维度 Cora/CiteSeer=121、PubMed=196、Photo=144；其余表中方法输出 8 维。不要替换成 `pgnn_8d_edge_e400`，后者不在参考表中。

展示名统一映射（内部键不变）：几何 `uniform`→**Scale-GNN**、`bc_skip`→**GeoAnD(ours)**、`proposed`→Proposed(ICML 2023)；下游 `ours_e400`→SimpleScale 移植、`ours_uniform3_e400`→Scale-GNN 3 层移植、`edge_lr004_e400`→GeoAnD。冻结参考表沿用制表时的原始标签。

## 重训入口

```bash
# 在仓库根目录执行
GPU=0 TAG=my_geometry bash reproduction/run_core.sh geometry
GPU=3 TAG=my_downstream bash reproduction/run_core.sh downstream
# 或顺序运行两项：
GPU=0 TAG=my_full_run bash reproduction/run_core.sh all
```

使用唯一 TAG。几何实验自动冻结源码（`geoand/`、`task/geoand/scripts/`、`tests/`、`configs/`、`docs/` 复制进批次 `source_snapshot/`），训练后导出四张总览 PDF。下游分三步重训 GeoAnD、七个旧编码器和原生 PGNN；后续阶段核验复用前一阶段的新结果，最终 120 项。无训练参数的 ICML 算法复用确定性锚点 `task/downstream_task/outputs/icml_anchor_20260928`（2026-09-28 由 `scripts/make_icml_anchor.py` 重建，与原 `bc_round2_20260915` 锚点的全部 ICML 产物逐位一致）并重新拟合/核验线性探针。所有下游阶段保存代码快照、环境、权重和表示。

最终检查几何 `batch_status.txt`（`complete_with_unsupported (540 completed, 10 unsupported)`），下游 `completion.json` 的 completed=expected=120、failure_count=0、audit_passed=true。日志或进程启动不代表完成。中断后应使用各原始入口的 `--resume`，保持原 output、参数和 reference；不要直接重新执行整条流水线覆盖已有阶段。

## GPU 感知调度（可选）

```bash
.venv/bin/python reproduction/schedule_core.py --tag <tag> [--poll 30]
```

91 个调度任务（55 个几何数据集/种子 + 12 组下游三依赖阶段）。仅向显存占用 ≤1 GiB、利用率 ≤10% 的卡派发；一卡一任务；几何需 ≥70,000 MiB 空闲，下游 ≥16,000 MiB；OOM 最多重试三次。几何任务从冻结 `source_snapshot` 以 `python -m geoand.compare_recovery` 执行。完成以调度目录 `completion.json` 的 `complete=true` 和 `final_audit/REPORT.md` 为准。

## 历史验证记录

- 2026-09-28：同代码（重构前逐字节一致的布局）在 graph-decoding 仓库完成全量重训（91 任务），下游分类表逐指标一致，几何 bc_skip/proposed 基本一致、uniform/gat/gin 有 GPU 非确定性级差异（METHOD_AND_EXPERIMENTS.md §8.2）。
- 2026-09-28（本次重构后）：单元测试 64/64、产物审计（1,080 dG + 120 预测）与两端冒烟通过，见仓库根 README 的"重构与验证"章节。

冒烟参数（仅验证流程，不与正式分数比较）：几何 moon、n=100、K=12、30 地标、2 轮、两种图 × 五方法，10/10 成功；下游 Cora seed0、GeoAnD、2 轮，1/1 完成且审计通过。
