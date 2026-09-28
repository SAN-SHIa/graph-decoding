# GeoAnD(GraphDecoding)方法与实验总结

> 本文档面向**后期重构与结果复现**,系统梳理本仓库的研究问题、方法实现、实验协议、关键结果与已知坑。
> 数据与结论截至 2026-09-24(最后一次 commit `feat: complete backbone`)。
> 历史注:仓库前身为 `/home/lirq/yanglei/graph-decoding`,早期批次 manifest 中记录的是旧路径。

---

## 目录

1. [项目定位与研究问题](#1-项目定位与研究问题)
2. [方法族谱与命名对照](#2-方法族谱与命名对照)
3. [主线几何恢复:方法细节](#3-主线几何恢复方法细节)
4. [批处理基础设施](#4-批处理基础设施)
5. [实验与结果总览(时间线)](#5-实验与结果总览时间线)
6. [各实验详细协议与结果](#6-各实验详细协议与结果)
7. [复现命令速查](#7-复现命令速查)
8. [重构注意事项(坑清单)](#8-重构注意事项坑清单)
9. [关键数字的文件索引](#9-关键数字的文件索引)

---

## 1. 项目定位与研究问题

**核心问题**:给定图结构(节点 + 边),不使用任何原始节点属性,能否恢复节点的隐藏几何特征(2D 坐标)?

本项目是 Sato(ICML 2023)《Graph Neural Networks can Recover the Hidden Features Solely from the Graph Structure》(arXiv:2301.10956)的扩展实现,围绕两条实验线展开:

| 实验线                  | 目录                                                   | 回答的问题                                                                                 | 状态             |
| ----------------------- | ------------------------------------------------------ | ------------------------------------------------------------------------------------------ | ---------------- |
| **主线:几何恢复** | `geoand/`、`configs/`、`task/geoand/scripts/`、根 `task/geoand/outputs/` | 仅凭图结构,哪种架构/输入/深度能最好地恢复合成流形与 Adult 的隐藏 2D 坐标(以 dG 度量)       | 多批完成         |
| **下游效用**      | `task/downstream_task/`                                   | 真实引文/共同作者图上,冻结表示 + 线性探针的节点分类准确率;由此演化出 B/C/BC/bc_skip 方法族 | 全部完成且过审计 |

> **已删除**:第三个子包 `geometry_task/`(机制验证:换掉监督信号后 ours 对 GraphSAGE/GAT 的优势是否消失)于 2026-09-24 删除。其 CUDA 批当时仅完成 10/108,无可引用结论;代码与协议可从 git commit `0d97111` 找回,task/geoand/outputs/ 未被 git 跟踪、已不可恢复。

**故事线(结论先行)**:

1. 主线上,密度缩放 GraphSAGE(`uniform`,报告名 Scale-GNN)显著优于 GAT/GIN 与 ICML2023 构造式恢复(Proposed);
2. 下游任务上,纯学习编码器(含 uniform)起初**全面落败**于 ICML2023 构造式恢复 → 逐轮消融发现两个有效成分:**B(地标最短路位置输入)** 与 **C(多跳游走目标)**;
3. B+C 再加"位置直连"(skip)得到 **bc_skip(报告名 GeoAnD)**:最终下游表(§6.6)Cora/PubMed/Photo 超 ICML2023 达 +5.0/+4.3/+10.3 pp(CiteSeer 落后),并全面超过 PGNN;反哺回几何主线后,**在全部 20 个可用 dataset×graph 条件上绝对最优**(§6.5),比 uniform 好 1–2 个数量级。

**两大核心实验**(用户重点关切,其余为支撑/消融):**§6.5 几何恢复五方法对比**、**§6.6 下游任务最终对比(bce400)**。

---

## 2. 方法族谱与命名对照

| 代码名 / config                             | 类与位置                                                    | 一句话描述                                                                          |          参数量 |
| ------------------------------------------- | ----------------------------------------------------------- | ----------------------------------------------------------------------------------- | --------------: |
| `legacy`                                  | `GraphSAGE_SimpleScale`,`geoand/models/simple_scale.py`          | 3 层 SAGE(5→128→128→64)+ 前两层密度门 + 输出 MLP 64→32→2                       |          53,922 |
| `uniform`(默认,报告名 **Scale-GNN**) | `GraphSAGE_UniformScale`,`geoand/models/uniform_scale.py`         | L 个完整 128 维 ScaledSAGEBlock(每块自带门+dropout)+ 纯 MLP 头 128→64→32→2       |     79,138(L=3) |
| `position_mlp`                            | `PositionMLP`,`geoand/models/position_mlp.py`                     | 500 地标最短路跳数 → log1p → 列 z-score → MLP 500→32→32→2,无消息传递          |          17,154 |
| `bc_skip`(报告名 **GeoAnD**)        | `BCSkip`,`geoand/models/bc_skip.py`                          | 37 维输入(5 字段+32 维地标投影)SAGE 主干 + 位置直连 skip 头(末层零初始化)           |          79,268 |
| `bc_skip_main` / `bc_skip_bypass`       | 同上,`ablation` 参数                                      | 只留主干 / 只留位置直连(bypass 与 position_mlp 数学等价)                            |     78,146 / — |
| `pgnn` / `pgnn_ones`                    | `PGNNEncoder`,`geoand/models/pgnn.py`                          | 官方 P-GNN(You et al. ICML 2019, commit 74a7d3e)两层 backbone + anchor-set 消息传递 |           4,902 |
| `gat`                                     | `geoand/models/baselines.py + geoand/training/recovery.py`                                      | 3 层 GATConv(16 heads×8 → 16×8 → 1),移植自 gnnrecover                           |          18,054 |
| `gin`                                     | 同上                                                        | 3 层 GINConv(MLP 5→128→128→2)                                                    |          67,074 |
| `proposed`                                | `recovery.py` + `model.py:Net/reconstruct`              | ICML2023 作者方法:地标 MDS 构造式恢复 + 标量缩放网络                                |          33,409 |
| 下游`ours` / `ours_uniform3`            | `task/downstream_task/models.py`                               | legacy / uniform 的下游移植(输出 8 维,边 BCE 训练)                                  | 53,352 / 79,336 |
| 下游`A`/`B`/`C`/`BC`/`bc_skip`    | `task/downstream_task/improvements.py`、`bc_optimization.py` | 见 §6.6                                                                            |              — |

图示资源:`figures/scale_gnn_framework.{png,pdf,svg}`(uniform/Scale-GNN 框架图,`figures/generate_scale_gnn_framework.py` 生成)、`docs/bc_skip_architecture_20260915.{png,svg}`(bc_skip 架构图)、`imgs/framework.png`(README 用总览图)。

**展示名统一映射(内部键 → 展示名)**:

| 内部键 | 模型类 | 展示名 |
|---|---|---|
| `legacy` | `GraphSAGE_SimpleScale` | SimpleScale |
| `uniform` | `GraphSAGE_UniformScale` | **Scale-GNN** |
| `position_mlp` | `PositionMLP` | PositionMLP |
| `bc_skip` | `BCSkip` | **GeoAnD(ours)** |
| `pgnn` / `pgnn_ones` | `PGNNEncoder` | P-GNN(structural / ones) |
| `gat` / `gin` | `geoand/models/baselines.py + geoand/training/recovery.py` | GAT / GIN |
| `proposed` | `Net` | Proposed(ICML 2023) |
| 下游 `ours_e400` | SimpleScale 移植 | ours(pre v1) |
| 下游 `ours_uniform3_e400` | Scale-GNN 3 层移植 | ours(pre v2) |
| 下游 `edge_lr004_e400` | GeoAnD 移植 | **GeoAnD(ours)** |

---

## 3. 主线几何恢复:方法细节

### 3.1 任务定义与评价度量 dG

**任务**:合成流形数据集的 2D 坐标被"隐藏",模型仅接触图结构派生的输入,输出每节点 2 维重建;训练时只有 70% 节点的真实坐标进入损失(传导式重建,非跨图泛化——测试节点仍在图中)。

**dG(旋转/反射不变的平均重建 MSE,越低越好)**,`geoand/evaluation/metrics.py`:

```
dG(A, B) = mean_i ‖ (A R)_i − B_i ‖²,   其中 R = U Vᵀ,  AᵀB = U Σ Vᵀ (SVD)
```

- 即先求 A→B 的**最优正交 Procrustes 对齐**(允许反射,不允许平移/缩放,不中心化),再取逐点平方误差均值;
- 训练损失直接用该函数(SVD 在计算图内,可反传);
- 三个报告变体(`geoand/cli.py`):`dG_all`(全节点)、`dG_train`、`dG_test` —— **每个子集各自独立做最优正交对齐**,因此 dG_test 不是全局对齐后在子集上的残差;
- 评估口径:训练结束后用**最终权重、dropout 关闭**前向一次,再算指标(与历史脚本"最后一次训练 forward(dropout 开启)"不同,见 §8.1)。gi

### 3.2 数据集(11 个,`geoand/data/datasets.py`)

moon、circles、spiral、swissroll2d(瑞士卷取 [0,2] 列投影)、scurve2d、clusters(make_blobs, 5 中心)、grid(70×70 网格 + 噪声)、ring、line、wave、adult。

- 请求 n=5000;**实际**:grid=4900(√n 取整),adult=2490(过滤 `age<90 且 1000<capital_gain<99999`,特征 `[age, log10(capital_gain)]` 后 z-score;数据文件 `geoand/data/adult.data` 为 UCI Adult 训练集原件,3,974,305 字节);
- 多数生成器内部固定 `random_state=0`,但 spiral/grid/ring/line/wave 用全局 numpy 随机流,由 `seed_everything(seed)` 在 `prepare_data` 前调用决定 —— seed 同时影响数据、划分(`torch.randperm(n)[:3500]`)与训练;
- **clusters 的 E-ball 图不连通(2 个分量)**,这是所有地标类架构(position_mlp/bc_skip/pgnn)在该条件下报错的根源(见 §8.3)。

### 3.3 图构建(`geoand/training/data.py`)

| 图           | 规则                                                              | 权重     |
| ------------ | ----------------------------------------------------------------- | -------- |
| KNN(有向)    | 每节点欧氏距离最近 K 个邻居(`np.argsort(D)[:, 1:K+1]`)          | 全部 1/n |
| E-ball(对称) | 边为所有`0 < D < ε` 对;`ε = percentile(D[D>0], 5.0) × 2.7` | 全部 1/n |

每种图训练一次模型,同一 run 内 EBALL 与 KNN 共享数据、划分与 seed。

### 3.4 节点输入特征(5 维,`geoand/training/data.py`)

```
data.x = [ int(无向平均度), n, zscore(谱得分), zscore(度/均值), zscore(聚类系数/均值) ]
          └────── 2 个全局常数 ──────┘  └────────── 3 个结构特征(密度门输入) ──────────┘
```

- 谱得分:`stationary(A)`(`eigs(A.T)` 主特征向量,归一化和为 n)后 `clip(≤5)` 再 z-score —— **不是标准 PageRank**,README 已澄清;
- 度与聚类系数在**对称化二值邻接**上计算(`compute_symmetric_graph_features`,聚类系数 = diag(A³)/(d(d−1))),先除以均值再 z-score;
- 消融出的三种输入模式:`global`(前 2 维)、`local`(后 3 维)、`global_local`(全部 5 维,**当前默认**);密度门永远吃后 3 维;
- 注意 log1p 差异:**只有 BCSkip 的 forward 对前 2 列做 log1p**;uniform / GAT / GIN 吃原始计数(§8.7)。

### 3.5 核心架构

**GraphSAGE_SimpleScale(legacy,`model.py:182`)** — 输入模式可选;`SAGEConv(→128)` → `×(1+Linear_3→128(density))` → LeakyReLU → Dropout(0.3) → `SAGEConv(128→128)` → 同上门 → `SAGEConv(128→64)` → LeakyReLU → `Linear(64→32)` → LeakyReLU → `Linear(32→2)`。深度消融时:浅层(1/2)用逐点 Linear(权重=lin_l+lin_r,等价自环图上的 SAGE)顶替被删卷积;深层(4/5)在 64 维投影前插入 128→128 SAGE 块,可选每块配独立门(`scale_extra_layers`)与 dropout(`dropout_extra_layers`)。

**GraphSAGE_UniformScale(uniform / Scale-GNN,`model.py:337`)** — L 个相同的 `ScaledSAGEBlock`(`model.py:320`):`LeakyReLU(SAGEConv(·,128) × (1+Linear(3,128)(density)))` + Dropout(0.3);首层输入 5 维;输出头纯 MLP `128→64→32→2`(LeakyReLU,无卷积/门/dropout)。构造顺序保证:同 seed 下各深度的公共块前缀(含门)与输出头初始权重一致(`fork_rng` 隔离)。**当前默认 L=3。**

**PositionMLP(`model.py:53`)** — `Linear(500→32)+LeakyReLU` → `Linear(32→32)+LeakyReLU` → `Linear(32→2)`,输入即 §3.6 的地标特征,无任何消息传递、无 dropout。

**BCSkip(GeoAnD,`model.py:79`)** — 双分支:

- 主干:`fields = [log1p(2 全局), 3 结构] ⊕ position_projection(positions)` 得 37 维 → `SAGEConv(37→128)→×(1+gate1)→LeakyReLU→Dropout` → `SAGEConv(128→128)→×(1+gate2)→LeakyReLU→Dropout` → `SAGEConv(128→64)→LeakyReLU` → `Linear(64→32)→LeakyReLU→Linear(32→2)`;
- 位置直连:`position_skip = Linear(32→32)+LeakyReLU+Linear(32→2)`,**末层零初始化**(初始时整体等价于纯 BC 主干;skip_only 消融保留默认初始化,因零头 + Procrustes 梯度退化,`model.py:125-127` 有注释);
- 输出 `z = trunk + position_skip(proj(positions))`;门/卷积权重 `normal(0, 1e-3)` 初始化。

**地标特征(`geoand/training/features.py`)** — `np.random.RandomState(seed)` 选 `min(n,500)` 个地标 → **无权无向最短路跳数**(BFS)→ `log1p` → 全图逐列 z-score;**要求连通图,否则显式报错**(不删点、不欧氏填充、不改图);只接受 edge_index,不读真实坐标/边长。

**GAT / GIN(`geoand/models/baselines.py + geoand/training/recovery.py`)** — 移植自 gnnrecover 并通过逐位等价测试(`tests/test_recovery.py`,forward+梯度 rtol=atol=0):GAT 为 `GATConv(5,16,heads=8)→LReLU→Dropout(.5)→GATConv(128,16,heads=8)→LReLU→Dropout(.5)→GATConv(128,2,heads=1)`;GIN 为 3 层 GINConv(每层 MLP `Linear(in,128)+LReLU+Linear(128,out)`)。当前协议下输入是**与 uniform 完全相同的固定 5 维张量**,无随机 one-hot 标识、无每 epoch 重采样(测试强制约束)。

**Proposed(ICML2023 作者方法,`recovery.py` + `model.py:413`)** — 两部分:

1. **预处理(CPU,一次性缓存,均值约 63 s)**:`pr = max(stationary(A), 1e-9)`;每节点出度 `degree`;边权 `scale = (degree_source / (pr·n²))^0.25`(KNN 的出度即 K;E-ball 按节点出度,对应 gnnrecover 的 `reconstruct_full`);`scipy shortest_path(directed=True, method='D')` 全对最短路;
2. **每 epoch(GPU float64)**:重采样 m=min(n,500) 个地标;不可达距离(inf)先置 0 再置为本矩阵有限最大值;`ssspd = (spd[selected][:,selected] 对称化)²`;`H = I − 11ᵀ/n`(注意是 **n 不是 m**,忠实复刻原版);`Ker = −H·ssspd·H/2`;`eigh` 后 `landmarks = V[:,-2:] · w[-2:]`(**特征值缩放,不开根号**);非地标节点复制最近地标行;最终 `rec = rec_orig × sqrt(net((n−3000)/3000))`,net 为 `Linear(1,128)→…→Linear(128,1)→Softplus` 标量缩放网络。

### 3.6 训练协议(主线所有方法共享)

- epochs=100,Adam lr=0.002,无 weight decay,无梯度裁剪(主线);全图前向,无 mini-batch;
- `seed_everything(seed)`(`model.py:13`):random/PYTHONHASHSEED/numpy/torch/cuda 全设 + `cudnn.deterministic=True, benchmark=False`;
- 损失 `dG(targets[train_ind], rec[train_ind])`;每方法训练前重置同一 seed;
- 每方法结束后 `gc.collect() + torch.cuda.empty_cache()`。

### 3.7 下游方法链(downstream_task,输出 8 维,边 BCE 训练)

公共骨架:`LandmarkEncoder` = 500 地标最短路(与 ICML 同种子)→ log1p → z-score → `Linear(500,32)+LReLU` → 与 log1p 后 5 字段拼成 37 维 → SAGE 37→128→128→64(前两层门+dropout 0.3)→ 头 64→32→8。

- **A(a_stable / StableScale)**:log1p 全局计数 + Linear(5,128) 投影 + 3 个残差 SAGE 块(消息 LayerNorm,正门控 `exp(0.5·tanh(Linear(3,128)))` 零初始化,残差系数 0.1)——**实验证明失败**;
- **B(b_landmark)**:地标位置输入(即上述骨架);
- **C(c_walk)**:legacy 架构 + 联合目标(边 BCE + 2/4/8 步随机游走端点 BCE,各半,游走头 `Linear(8,8)` 无偏置单位阵初始化);
- **BC / bc_skip**:B 编码器 + C 目标;bc_skip 再加位置直连(32→32→8,零初始化末层)。

---

## 4. 批处理基础设施

### 4.1 `run_knn_eball.sh`(主线标准批协议)

- **矩阵**:11 dataset/K 对 × seeds 0–4 × 2 图(E-ball/KNN)= 110 个 run(每 run 内 EBALL+KNN 两次训练)。
- **dataset/K 表**:moon 900、circles 900、spiral 950、swissroll2d 670、scurve2d 730、clusters 770、grid 1280、ring 730、line 1080、wave 650、adult 558。
- **环境变量**:`GPU`(映射单卡到 CUDA_VISIBLE_DEVICES,默认 0)、`SEEDS`(默认 "0 1 2 3 4")、`PYTHON`(默认 .venv/bin/python)。
- **参数**:`--config`(默认 configs/default.yaml,批启动时拷贝为 `batch_config.yaml` 并全程使用该快照)、`--seed`、`--input-features`、`--num-layers`、`--dropout-p`、`--architecture {legacy,uniform,position_mlp,bc_skip,pgnn,gat,gin,proposed}`、`--compare-input-features`、`--compare-depths D…`(必须含 3)、`--scale-extra-layers/--no-scale-extra-layers`、`--dropout-extra-layers/--no-dropout-extra-layers`、`--reference-dir`、`--no-viz`、`--dry-run`。
- **流程**:tmux 会话名(或 `knn_eball`)作为批名 → `geoand.logging.create_experiment_dir` 生成 `task/geoand/outputs/<批名>_<时间戳>_<短时间戳>/` 并 export `GRAPH_DECODING_EXPERIMENT_DIR` → `task/geoand/scripts/snapshot_experiment.py` 冻结源码到 `<批>/source_snapshot/`,**后续训练/汇总全部执行冻结代码** → `batch_status.txt` 状态机(running/complete/failed exit N)。
- **增量汇总**:每个 dataset/seed 完成后调 `summarize_input_ablation.py` 或 `summarize_depth_ablation.py` 刷新 `all_metrics.csv`、`summary.csv`/`depth_summary.csv`、`paired_deltas.csv`/`paired_depth_deltas.csv`、`depth_comparison.md` 与深度对比图(PNG/PDF/SVG,对数轴);批末校验期望 run 数。
- **`run_knn_eball_tolerant.sh`**:`set -uo pipefail`(不 -e),单数据集失败记入 `failed_runs.txt` 继续跑;存在原因就是地标架构遇 clusters E-ball 不连通会崩(每个地标批次的 failed_runs.txt 恰好是 5 行 `[seed] clusters`)。

### 4.2 五方法配对批 `task/geoand/scripts/run_recovery_comparison.py`

协议常量 `PROTOCOL='structural5_lr002_v2'`;`geoand/compare_recovery.py` 每个 dataset×seed 只构建一次数据/图/划分,**五方法(uniform, bc_skip, gat, proposed, gin)共享同一批张量**,每方法训练前重置同 seed。

- 产物:`batch_protocol.json`、`batch_status.txt`、`runs/<dataset>-seed<seed>/`(protocol.json、shared_data.npz、graph_{eball,knn}.npz、各方法 training_*.csv/.json/.pt/.npz 与 aligned_*.npz)、增量刷新的 `all_metrics.csv / summary.csv / paired_deltas.csv / comparison.md / unsupported.csv`;
- 一致性机检:同 (dataset,seed,graph) 内 targets/split/graph/structural_fields 的 sha256 必须唯一,protocol_version 必须唯一,无重复 fit;
- **resume**:`--resume` 要求协议/数据集/种子列表完全一致;complete 的 case 跳过,不完整的归档到 `incomplete_attempts/`,并冻结新源码修订到 `revisions/`;
- **unsupported 机制**:bc_skip 遇非连通图写 `unsupported.json` 后跳过该法,其余方法照跑;最终状态 `complete_with_unsupported (540 completed, 10 unsupported)`,完成校验 `completed + unsupported == 550`。

### 4.3 源码快照 `task/geoand/scripts/snapshot_experiment.py`

拷贝 README、run_knn_eball.sh、`geoand/*.py`、`geoand/*.data`、`task/geoand/scripts/*.py`、`tests/*.py`、`configs/*.yaml`、`docs/*.md` 及绘图字体到 `<批>/source_snapshot/`,写 `experiment_manifest.json`(逐文件 sha256、Python 版本 3.12.14、CUDA_VISIBLE_DEVICES、完整包环境)。目的:历史批次不受仓库后续修改影响,可独立复跑。

### 4.4 `metrics.csv` schema(主线 24+ 列,核心列)

`dataset, seed, n, graph(EBALL/KNN), architecture, input_features, in_channels, num_layers, scale_extra_layers, num_scale_branches, dropout_p, dropout_extra_layers, num_dropout_sites, num_parameters, train_seconds, epochs, lr, train_nodes, test_nodes, dG_all, dG_train, dG_test, landmarks, position_preprocessing_seconds, anchor_sets, anchor_preprocessing_seconds, recovery_preprocessing_seconds`

---

## 5. 实验与结果总览(时间线)

| 日期           | 批次/事件                                                                                                                                                      | 规模        | 结论一句话                                                                                                                |
| -------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------- | ------------------------------------------------------------------------------------------------------------------------- |
| 2026-09-07     | `visual_s_20260907_1205`(logs_overnight.log 所属)                                                                                                            | 11×5       | 早期 legacy 模型基线;README 主表 KNN vs E-ball                                                                            |
| 2026-09-08     | commit`add downstream & geometry task`                                                                                                                       | —          | 两个子包入场                                                                                                              |
| 2026-09-09     | `input_ablation`                                                                                                                                             | 330 fits    | global_local 14/22 最优、global 8、local 0                                                                                |
| 2026-09-12     | `depth_ablation`(legacy 1–5 层)                                                                                                                             | 550 fits    | 最佳深度计数 {3:13, 4:9}                                                                                                  |
| 2026-09-12     | `depth_scaled`(新增层加门)                                                                                                                                   | 550 fits    | 5 层加门后 dG 中位降 46%;计数变 {3:3,4:11,5:8}                                                                            |
| 2026-09-13     | `depth_uniform`(uniform 1/2/3/4/5/6/8/10)                                                                                                                    | 880 fits    | 3 与 4 层各 7/22;**选 3 层**(省 29.7% 参数/31.5% 时间)                                                              |
| 2026-09-14     | `docs/final_3layer_config.md` 定稿,default.yaml 固化 uniform 3 层                                                                                            | —          | —                                                                                                                        |
| 2026-09-15     | 下游`abc_round1`(A/B/C/BC)、`bc_round2`(BC 优化)、`pgnn_comparison`(2026-09-28:前两者与 pgnn_comparison 的 outputs 删除;bc_round2 保留为 ICML 锚点)                                                                                      | 144/180/96  | B、C 有效;bc_skip 3/4 数据集超 ICML2023                                                                                   |
| 2026-09-16/17  | 主线`knn_eball_{position_mlp, bc_skip, pgnn, pgnn_ones, bc_skip_main, bc_skip_bypass, default, 重跑}`                                                        | 各 110      | bc_skip 18/20 条件最低;bc_skip_bypass≡position_mlp                                                                       |
| 2026-09-17     | commit`feat: all in one`;`rerun_20260917` 复现校验                                                                                                         | —          | 同配置跨批波动 2–16%(GPU 非确定性)                                                                                       |
| 2026-09-16     | 下游`simplification`(六组消融;2026-09-28 删除)                                                                                                                               | 168         | 选出 position_only(17,416 参数,容差内)                                                                                    |
| 2026-09-17–20 | 下游`edge_bce_tuning`→`baselines_bce400`→`pgnn_bce400`                                                                                                 | 108+24 新训 | bc_skip 定 lr .004/400 轮纯边 BCE,基线同预算重训(9 法复用)并新增 P-GNN ——**合并产出下游最终表(§6.6 核心实验二)** |
| 2026-09-18     | `recovery_comparison_20260918`(旧协议:随机标识+lr.001)                                                                                                       | 550         | 已被 v2 协议取代;2026-09-28 重构时按激进清理删除(outputs 未跟踪,不可恢复)                                                 |
| 2026-09-20     | **`recovery_structural5_lr002_20260920_174242`(最终五方法批)**                                                                                         | 540+10      | **bc_skip 20/20 可用条件绝对最优**;uniform 第二;GAT/GIN 失败                                                        |
| 2026-09-24     | commit`feat: complete backbone`,整理为 geo-and;**删除 geometry_task 子包**(机制验证,当时 10/108 未完成;代码可从 git `0d97111` 恢复,outputs 不可恢复) | —          | 当前状态                                                                                                                  |

**未完成/无结果**:渗流实验(`run_percolation_moon.sh`)框架在但 outputs 无任何结果目录,且 `task/geoand/scripts/test_percolation.py` 有 `datetime` 未导入的 NameError 隐患(§8.9);2026-09-28 重构时连脚本一并删除(git 历史可恢复)。

---

## 6. 各实验详细协议与结果

> **两大核心实验:§6.5(几何恢复五方法对比)与 §6.6(下游最终对比 bce400)**;其余小节为支撑性消融与历史轮次。

### 6.1 早期 KNN vs E-ball(README 主表,旧评估口径)

dG(旧口径)10 数据集:除 scurve2d、clusters、ring 三处 KNN 更好外,**E-ball 普遍更好**(moon 0.0051 vs 0.0864;spiral 1.38 vs 97.21)。完整表见 `README.md:68-79`。此为早期 legacy 模型结果,仅作方向参考。

### 6.2 输入特征消融(`task/geoand/outputs/input_ablation_20260909_193545_*`,330 fits,legacy 3 层)

5 种子 dG_all 均值(粗体为该行最优;完整 22 行表在该批 `summary.csv`/`comparison.md`):

| dataset/graph              |         global 2D | local 3D |   global+local 5D |
| -------------------------- | ----------------: | -------: | ----------------: |
| moon EBALL                 |           0.00914 |  0.01904 | **0.00899** |
| moon KNN                   |           0.04311 |  0.07354 | **0.04009** |
| circles EBALL              |           0.24743 |  0.27617 | **0.23350** |
| grid EBALL                 |           0.15004 |  0.15389 | **0.12707** |
| scurve2d EBALL             |           0.02619 |  0.10184 | **0.01720** |
| swissroll2d EBALL          |           0.33381 |  0.50846 | **0.21208** |
| wave EBALL                 |           2.61271 |  7.68348 | **0.99061** |
| ring EBALL                 | **0.00472** |  0.00771 |           0.00602 |
| line EBALL                 | **0.02216** |  0.04768 |           0.02569 |
| adult EBALL                | **0.03271** |  0.06377 |           0.03388 |
| (其余 12 行见 summary.csv) |                   |          |                   |

**结论**:global_local 在 22 条件中最优 14 次、global 8 次、local 0 次(local 在 21/22 条件差于 global)。5 维拼接成为默认输入。边界声明:未隔离输入尺度/初始化/乘性交互/固定 100 轮预算收敛等混杂因素。

### 6.3 深度消融(三批)

**(a) legacy 无新增层门(`depth_ablation_20260912_151854`,550 fits)**:最佳 held-out 均值计数 {1:0, 2:0, **3:13**, 4:9, 5:0}。

**(b) legacy 新增层加密度门(`depth_scaled_20260912_174810`,550 fits,对照 a)**:4/5 层每个新增 128→128 卷积配独立 `Linear(3,128)` 门(`LeakyReLU(SAGEConv × (1+gate))`,不加新 dropout)。配对改善:4 层 18/22 条件(中位 −15.1%)、5 层 21/22(中位 **−46.0%**);最佳计数变 {3:3, **4:11**, 5:8}。复现对照(结构未变的 1–3 层跨 GPU 批):中位相对差 0.6%–12.3%,单 fit 最大绝对差 dG_all 达 43(GPU scatter_add 非确定性)。

**(c) uniform 完整深度消融(`depth_uniform_20260913_095927`,880 fits,深度 {1,2,3,4,5,6,8,10})**:

最佳 held-out 均值计数(All 与 Held-out 完全一致):**{3:7, 4:7}, 5:3, 6:3, 8:1, 10:1**。

held-out dG_test 均值±std 代表行(完整 22×8 表在该批 `depth_comparison.md`):

| dataset/graph     |            3 层 |             4 层 |   最优深度 |
| ----------------- | --------------: | ---------------: | ---------: |
| moon EBALL        |          0.0219 |           0.0153 | 5 (0.0109) |
| moon KNN          |          0.0301 |           0.0271 | 5 (0.0240) |
| circles EBALL     |          0.2695 | **0.2593** |          4 |
| clusters EBALL    | **3.620** |            4.469 |          3 |
| spiral KNN        | **56.11** |            90.74 |          3 |
| swissroll2d EBALL |           0.871 |  **0.580** |          4 |
| wave KNN          |           11.90 |  **11.66** |          4 |

**最终选 3 层的依据(`docs/final_3layer_config.md`)**:

1. 3/4 层赢的条件数打平(7 vs 7),all-node 与 held-out 选择 22/22 一致;
2. 跨种子变异系数:3 层 0.409 ≈ 4 层 0.415,均低于 5/6/8/10 层(0.51–0.63);
3. 参数 79,138 vs 112,546(**少 29.7%**),平均单次训练 3.63 s vs 5.30 s(**快 31.5%**);
4. 免责:3 层非逐数据集最优;E-ball 且允许逐集调参时 4 层仍值得验证。

固化:`configs/default.yaml` = `configs/depth_dropout.yaml` = uniform / global_local / 3 层 / scale_extra_layers true / dropout 0.3 / dropout_extra_layers true。

### 6.4 主线架构对比批(`task/geoand/outputs/knn_eball_*`,tolerant 协议,均 5 种子 dG_all 均值)

| dataset/graph                                        | uniform |      position_mlp |      bc_skip 完整 | bc_skip_main |       pgnn |  pgnn_ones |
| ---------------------------------------------------- | ------: | ----------------: | ----------------: | -----------: | ---------: | ---------: |
| moon EBALL                                           |  0.0220 |           0.00183 | **0.00135** |      0.00416 |      0.442 |      0.867 |
| circles EBALL                                        |  0.2721 |           0.00067 | **0.00058** |      0.00121 |      0.487 |      0.621 |
| spiral KNN                                           |   43.75 |             0.477 |   **0.263** |        0.536 |      140.5 |      141.7 |
| swissroll2d EBALL                                    |  0.8498 |            0.2020 |  **0.1343** |       0.1536 |       67.8 |       91.1 |
| grid EBALL                                           |  0.1453 |           0.00060 | **0.00024** |      0.00056 |      0.190 |      0.190 |
| ring EBALL                                           |  0.0102 |           0.00241 | **0.00085** |      0.00090 |      0.500 |      0.926 |
| line EBALL                                           |  0.0273 | **0.00093** |           0.00229 |      0.00419 |      0.170 |      0.155 |
| wave KNN                                             |   11.93 |            0.0951 |  **0.0217** |       0.0458 |       22.2 |       22.2 |
| adult KNN                                            |  0.0307 |            0.0159 |  **0.0046** |       0.0092 |       1.98 |       1.95 |
| clusters EBALL                                       |    3.30 |        不连通失败 |        不连通失败 |   不连通失败 | 不连通失败 | 不连通失败 |
| (完整 22 行见`task/geoand/outputs/model_comparison_final.csv`) |         |                   |                   |              |            |            |

要点:

- **bc_skip 完整版在 20 个可比条件中 18 个最低**(例外:line EBALL 由 bypass 最低、scurve2d EBALL 由 main_only 最低);
- `task/geoand/outputs/bc_skip_ablation_summary.csv`:main_only 普遍比完整版差 2–3 倍;bypass_only 与 position_mlp 数值逐位相同(架构数学等价);
- 官方 P-GNN 在该 dG 协议下全面最差(4,902 参数,anchor-set 稀疏消息对稠密重建不利);pgnn(structural 输入)普遍好于 pgnn_ones;
- 复现校验(`rerun_20260917/`):uniform 同配置两批相对差 2.5–16%;bc_skip 两批差 0.02%(更稳定)。

### 6.5 核心实验一:五方法几何恢复最终对比(`task/geoand/outputs/recovery_structural5_lr002_20260920_174242`,协议 `structural5_lr002_v2`)

> 可视化已生成:`<批>/reconstruction_comparison/seed0/`(51 个文件,每数据集 EBALL/KNN 行 × GT/Uniform/BCSkip/GAT/Proposed/GIN 列,shared/full 两种视图,PNG+PDF+HTML 索引,`metric_verification.csv` 复核 dG)。

**协议**:11 数据集 × 5 种子 × 2 图 × 5 方法 = 550 fits(540 完成 + 10 unsupported);五方法全部 Adam lr=0.002、100 epochs;GAT/GIN 吃与 uniform 完全相同的固定 5 维张量;每 case 图/划分/目标只构建一次,sha256 机检配对;评估 = 最终权重 + dropout 关闭(+Proposed 用最后一次采样地标)。

**dG_test 5 种子均值(comparison.md 完整表;粗体 = 该行最优)**:

| dataset     | graph | uniform |           bc_skip |   gat | proposed |     gin |
| ----------- | ----- | ------: | ----------------: | ----: | -------: | ------: |
| moon        | EBALL |  0.0221 | **0.00141** | 20.58 |    0.423 |  8.27e6 |
| moon        | KNN   |  0.0274 | **0.00229** | 12.70 |    0.372 | 1.22e10 |
| circles     | EBALL |  0.2709 | **0.00061** | 6.129 |    0.179 | 4.48e10 |
| circles     | KNN   |  0.5325 | **0.00068** | 11.94 |    0.114 |  5.01e6 |
| clusters    | EBALL |  3.6314 |       unsupported | 440.0 |    32.70 |  6.71e5 |
| clusters    | KNN   |  1.0361 |       unsupported | 30.93 |    31.71 |  3.59e7 |
| grid        | EBALL |  0.1438 | **0.00026** | 1.581 |    0.572 |  2.73e7 |
| grid        | KNN   |  0.1004 | **0.00037** | 3.582 |    0.515 |  3.65e7 |
| line        | EBALL |  0.0269 |           0.00230 | 0.291 |    0.485 |  1.07e7 |
| line        | KNN   |  0.0220 | **0.00122** | 1.458 |    0.516 |  5.41e5 |
| ring        | EBALL |  0.0107 | **0.00088** | 25.49 |    0.224 |    1788 |
| ring        | KNN   |  0.0109 | **0.00132** | 8.296 |    0.101 |    7312 |
| scurve2d    | EBALL |  0.0364 | **0.00689** | 11.72 |    1.121 |  5.99e9 |
| scurve2d    | KNN   |  0.0264 | **0.00805** | 23.09 |    0.370 |    4074 |
| spiral      | EBALL |   13.61 |  **0.2034** | 557.6 |    45.37 |  3.72e6 |
| spiral      | KNN   |   60.21 |  **0.2905** | 889.3 |    33.78 |  1.01e8 |
| swissroll2d | EBALL |  0.8694 |  **0.1337** | 169.6 |    41.74 |  1.92e6 |
| swissroll2d | KNN   |  0.9649 |  **0.1975** | 205.1 |    22.40 |  9.44e7 |
| wave        | EBALL |  1.4239 | **0.02200** | 15.22 |    38.59 |  3.96e4 |
| wave        | KNN   |  11.963 | **0.02124** | 15.19 |    39.44 |  2.99e4 |
| adult       | EBALL |  0.0345 | **0.00250** | 6.592 |    1.095 |  7.15e4 |
| adult       | KNN   |  0.0350 | **0.00502** | 9.136 |    0.458 |    4316 |

**全局统计与配对结论**:

| 指标             |           bc_skip | uniform |              proposed |    gat |    gin |
| ---------------- | ----------------: | ------: | --------------------: | -----: | -----: |
| dG_test 全局均值 |   **0.045** |    4.32 |                 13.29 | 112.07 | 2.88e9 |
| 参数量           |            79,268 |  79,138 |                33,409 | 18,054 | 67,074 |
| 训练秒(fit)      |              4.12 |    3.95 |                  1.04 |  11.65 |   3.46 |
| 预处理秒         | 10.57(CPU 最短路) |      — | 63.39(CPU 全对最短路) |     ~0 |     ~0 |

- **bc_skip 在全部 20 个可用条件绝对最优**,相对 uniform 配对差 ΔdG_test = −4.47(逐 case 胜率 100/100),通常好 1–2 个数量级;
- uniform 第二;proposed 仅 14/110 case 反超 uniform(circles 全部 + spiral KNN 4 seed);
- **GAT/GIN 在该协议下失败**:GAT 多在 1–900;GIN 数值发散至 1e3–1e10(std 常大于 mean,seed 间发散程度差异巨大)——固定 5 维输入 + 100 步 + 小权重初始化下远未收敛;
- 与旧批(`recovery_comparison_20260918`,lr=.001+随机标识)对比见批内 `comparison_to_previous.csv`:uniform/bc_skip/proposed 几乎不变(比值≈1),GAT/GIN 换固定 5 维输入后互有大幅涨跌。

**可视化**:`task/geoand/scripts/visualize_recovery_comparison.py <批> --seed 0` → `<批>/reconstruction_comparison/seed0/`(每数据集 EBALL/KNN 行 × GT/五方法列,PNG+PDF+HTML 索引;shared 视图用 GT 中心 97% 子集,full 视图全节点;`metric_verification.csv` 重算并核对 all/test dG,不匹配即抛错)。

### 6.6 核心实验二:downstream_task 最终对比(bce400 协议)

**最终表**(tuned 探针测试 Accuracy %,3 种子均值±样本 std;来源:`task/downstream_task/outputs/baselines_bce400_20260918/REPORT.md` tuned 表 + `pgnn_bce400_20260920/REPORT.md` 的 `pgnn_native_edge_e400` 行,ICML 行两批一致为核验复用):

| Method                 |                    Cora |                CiteSeer |                  PubMed |            Amazon Photo |
| ---------------------- | ----------------------: | ----------------------: | ----------------------: | ----------------------: |
| GCN                    |           26.56 ± 2.87 |           32.68 ± 1.77 |           40.90 ± 6.65 |           33.25 ± 6.57 |
| GAT                    |           39.74 ± 3.29 |           39.62 ± 3.61 |           57.00 ± 0.10 |           60.02 ± 5.16 |
| GIN                    |           21.93 ± 0.13 |           26.09 ± 0.00 |           29.60 ± 0.26 |           30.02 ± 0.43 |
| GraphSAGE              |           31.33 ± 4.33 |           32.13 ± 4.02 |           52.07 ± 2.47 |           48.68 ± 5.46 |
| PNA                    |           21.53 ± 2.57 |           33.74 ± 2.30 |           36.03 ± 2.99 |           28.79 ± 6.06 |
| PGNN                   |           62.44 ± 2.02 |           59.53 ± 0.68 |           62.00 ± 2.97 |           67.56 ± 1.34 |
| ICML 2023              |           66.27 ± 2.02 | **67.07** ± 0.86 |           70.10 ± 2.99 |           70.04 ± 2.15 |
| ours(pre v1)           |           41.68 ± 0.54 |           37.86 ± 0.66 |           55.83 ± 0.75 |           67.81 ± 0.92 |
| ours(pre v2)           |           36.65 ± 2.34 |           37.31 ± 2.34 |           58.93 ± 1.16 |           63.58 ± 1.82 |
| **GeoAnD(ours)** | **71.29 ± 1.28** |           62.04 ± 1.79 | **74.40 ± 1.77** | **80.31 ± 2.03** |

**行名 → 代码名对照(溯源用)**:

| 表中行名                  | 代码/REPORT 方法名        | 说明                                                                                   |
| ------------------------- | ------------------------- | -------------------------------------------------------------------------------------- |
| GCN/GAT/GIN/GraphSAGE/PNA | `gcn_e400` 等           | 五种标准 GNN 编码器,baselines_bce400 新训练                                            |
| PGNN                      | `pgnn_native_edge_e400` | 官方 P-GNN 原生维度(Cora/CiteSeer 121、PubMed 196、Photo 144),pgnn_bce400 批           |
| ICML 2023                 | `icml2023`              | 构造式恢复,跨批复用(核验一致)                                                          |
| ours(pre v1)              | `ours_e400`             | legacy GraphSAGE_SimpleScale 的下游移植                                                |
| ours(pre v2)              | `ours_uniform3_e400`    | uniform 3 层(Scale-GNN)的下游移植                                                       |
| GeoAnD(ours)              | `edge_lr004_e400`       | bc_skip 编码器 + 纯边 BCE;由`edge_bce_tuning_20260917` 仅用验证集选出 lr=.004/400 轮 |

**协议**:Cora/CiteSeer/PubMed/Photo 四图(取最大连通分量,**raw.x=None 彻底丢弃属性**;Planetoid 公开划分过滤到 LCC,其余每类 20 训练+30 验证);所有编码器统一 lr=0.004、400 轮、**纯边 BCE**(正负 1:1,≤50000 正边/轮,无游走目标),最终轮冻结;探针 = tuned(训练节点 StandardScaler + 验证选 C∈{0.01…100}),author 口径并列存于 REPORT。报告自带的边界声明:BC(GeoAnD)额外有地标/锚点特征,不是同输入消融;400 轮增加训练预算,不代表同计算成本或统计显著优势。

**结论**:GeoAnD 在 Cora/PubMed/Photo 上超 ICML2023 达 +5.0/+4.3/+10.3 pp(CiteSeer 落后 5.0 pp),并全面超过 PGNN(+8.9/+2.5/+12.4/+12.8 pp);两个 pre 版(纯消息传递缩放,无地标)与五种标准 GNN 均远落后,坐实"地标最短路位置输入 + 位置直连"是收益来源。

#### 演化历史(支撑实验,非最终口径)

**(a) 基线轮(`task/geoand/outputs/verification_cuda`,108/108;该批 2026-09-28 删除,结论数值见本节;lr=.002/100 轮 + 边 BCE)**:

| 方法                       |                  Cora |              CiteSeer |             PubMed |              Photo |
| -------------------------- | --------------------: | --------------------: | -----------------: | -----------------: |
| **icml2023(构造式)** | **66.27**±2.02 | **67.07**±0.86 |        70.10±2.99 |        70.04±2.15 |
| gat                        |                 41.64 |                 36.45 |              58.37 |              64.76 |
| ours(legacy)               |                 33.37 |                 32.53 |              55.87 |              57.17 |
| ours_uniform3              |                 34.61 |                 34.64 |              52.93 |              55.29 |
| sage                       |                 35.15 |                 33.84 |              49.00 |              43.78 |
| structural_lr              |                 27.32 |                 32.58 |              52.00 |              44.60 |
| gcn / gin / pna            |    22.4 / 22.6 / 26.1 |    28.5 / 26.1 / 29.2 | 35.7 / 31.5 / 37.2 | 28.7 / 30.8 / 31.8 |
| paper_input_lr             |                 14.24 |                 23.08 |              34.00 |              21.16 |

→ 学习编码器全败给 ICML2023 构造式恢复,触发改进轮。

**(b) A/B/C 第一轮(`task/geoand/outputs/abc_round1_20260915`,144/144;该批 2026-09-28 删除,结论数值保留于 `task/downstream_task/IMPROVEMENT_RESULTS.md`;lr=.002/100 轮,边+游走目标)**:

| 方法           |        Cora |    CiteSeer |      PubMed |       Photo |
| -------------- | ----------: | ----------: | ----------: | ----------: |
| B:地标位置     | 49.00±5.59 | 55.10±1.89 | 66.10±0.82 | 59.44±3.03 |
| C:多跳目标     | 36.72±3.13 | 37.81±0.77 | 55.80±1.87 | 60.23±1.04 |
| **B+C**  | 57.19±1.84 | 56.76±0.63 | 70.43±2.10 | 62.01±3.74 |
| A:稳定缩放残差 |       30.42 |       32.33 |       52.77 | 43.77(失败) |

B−旧Ours = +15.6/+22.6/+10.2/+2.3(12/12 胜);BC−B = +8.2/+1.7/+4.3/+2.6;BC−ICML = −9.1/−10.3/+0.3/−8.0(仅 PubMed 均值微正,2/3 种子,不可宣称超越)。

**(c) BC 第二轮(`task/geoand/outputs/bc_round2_20260915`,180/180,过 audit;lr=.002,边+游走目标,checkpoints 100/200 轮)**:

| 方法(200 轮)                   |                  Cora |              CiteSeer |                PubMed |                 Photo |
| ------------------------------ | --------------------: | --------------------: | --------------------: | --------------------: |
| **BC+位置直连(bc_skip)** | **70.35**±1.35 |           65.76±1.31 | **76.93**±0.21 | **81.90**±2.25 |
| ICML 2023                      |           66.27±2.02 | **67.07**±0.86 |           70.10±2.99 |           70.04±2.15 |
| 原 BC                          |           64.88±2.42 |           57.52±3.54 |           71.37±3.27 |           72.62±2.69 |
| BC+距离重构                    |                 63.02 |                 56.26 |                 71.77 |                 78.86 |
| BC+直连+重构                   |                 70.75 |                 64.50 |                 76.13 |                 81.58 |
| 去缩放直连+重构对照            |                 69.36 |                 64.86 |                 77.43 |                 80.35 |
| 无图卷积 MLP+重构对照          |                 65.14 |                 60.18 |                 71.93 |                 75.63 |

- bc_skip(200) 对 ICML 逐种子差:Cora +4.08(3/3 胜)、CiteSeer −1.31(0/3)、PubMed +6.83(3/3)、Photo +11.86(3/3);
- 预算控制证明不只是多训:skip100−BC100 = +10.5/+6.4/+5.5/+11.7,位置直连在两个预算下均 12/12 优于原 BC;
- 机制:距离重构与 VICReg 式正则无一致收益;缩放分支非全部来源;选择规则(预声明、仅验证集)选位置直连;
- 审计(`task/geoand/scripts/audit_bc_optimization.py`):180/180、与第一轮逐位一致、探针 720 组重算一致。

**(d) 协议定型轮**:P-GNN 对照(96/96,lr=.002/200);精简消融(168/168,六组选 `position_only` 17,416 参数,验证差 −0.43pp 在容差内);`edge_bce_tuning_20260917` 扫 lr×轮数定出 **lr=.004/400 纯边 BCE**(去掉游走目标);`baselines_bce400_20260918` 七种基线同预算重训、`pgnn_bce400_20260920` 加 P-GNN —— 二者合并即上面的最终表。

### 6.7 渗流实验(框架在、无结果)

`run_percolation_moon.sh` + `task/geoand/scripts/test_percolation.py`:moon 上扫 E-ball 百分位 p∈[0.1,30] 步长 0.1,记录 LCC ratio/平均度/dG 的关系。**outputs 无任何结果目录**;脚本有 `datetime` 未导入 bug 与 caffeinate/tmux(macOS 遗留)依赖,2026-09-28 已连同脚本删除(git 历史可恢复)。

---

## 7. 复现命令速查

**环境**(Python 3.12,uv):

```bash
cd geo-and
uv venv --python 3.12 && uv pip install -r requirements.txt && source .venv/bin/activate
.venv/bin/python -m unittest discover -s tests -v   # 单元/等价性测试
```

关键版本:torch 2.8.0、torch-geometric 2.6.1、numpy 2.3.3、scipy 1.16.2、scikit-learn 1.7.2。

**主线单次运行**:

```bash
# 当前默认(uniform 3 层,moon)
.venv/bin/python geoand/cli.py --config configs/default.yaml

# 单数据集指定 K 与 seed
.venv/bin/python geoand/cli.py --dataset moon --K 900 --seed 0

# bc_skip / 消融变体 / 基线(configs/{bc_skip,bc_skip_main,bc_skip_bypass,position_mlp,pgnn,pgnn_ones,gat,gin,proposed}.yaml)
.venv/bin/python geoand/cli.py --config configs/bc_skip.yaml --no-viz
```

**标准批(11×5×2)**:

```bash
GPU=0 bash run_knn_eball.sh --no-viz                 # 默认 uniform 3 层
bash run_knn_eball.sh --dry-run                      # 只打印 55 条命令
# 复现深度消融(880 fits)
GPU=2 bash run_knn_eball.sh --config configs/depth_dropout.yaml --compare-depths 1 2 3 4 5 6 8 10 --no-viz
# 复现输入消融(330 fits,legacy)
GPU=0 bash run_knn_eball.sh --architecture legacy --compare-input-features --no-viz
# 地标类架构需容错版(clusters E-ball 不连通会失败)
bash run_knn_eball_tolerant.sh configs/bc_skip.yaml 0 1 2 3 4
```

**五方法配对批(550 fits,最终结果)**:

```bash
.venv/bin/python task/geoand/scripts/run_recovery_comparison.py --gpu 1
.venv/bin/python task/geoand/scripts/run_recovery_comparison.py --gpu 1 --seeds 0 --datasets moon   # 子集
.venv/bin/python task/geoand/scripts/run_recovery_comparison.py --output task/geoand/outputs/YOUR_BATCH --summarize-only  # 只刷汇总
.venv/bin/python task/geoand/scripts/run_recovery_comparison.py --output task/geoand/outputs/YOUR_BATCH --resume           # 断点续跑
.venv/bin/python task/geoand/scripts/visualize_recovery_comparison.py task/geoand/outputs/recovery_structural5_lr002_20260920_174242 --seed 0
```

**downstream_task**:

```bash
.venv/bin/python task/downstream_task/prepare_data.py --datasets Cora CiteSeer PubMed Photo --reference
.venv/bin/python task/downstream_task/run.py --datasets Cora CiteSeer PubMed Photo --seeds 0 1 2 --epochs 100 --jobs 3 --threads 1 --output task/downstream_task/outputs/verification
DOWNSTREAM_GPU=3 bash task/downstream_task/run_cuda.sh --datasets ... --output task/downstream_task/outputs/verification_cuda
.venv/bin/python -B task/downstream_task/run_improvements.py --output task/downstream_task/outputs/abc_round1_20260915 --detach
.venv/bin/python -B task/downstream_task/run_bc_optimization.py --output task/downstream_task/outputs/bc_round2_20260915 --detach
OMP_NUM_THREADS=1 .venv/bin/python -B task/geoand/scripts/audit_bc_optimization.py task/downstream_task/outputs/bc_round2_20260915 --save
```

**摘要刷新**:

```bash
.venv/bin/python task/geoand/scripts/summarize_input_ablation.py task/geoand/outputs/YOUR_INPUT_BATCH
.venv/bin/python task/geoand/scripts/summarize_depth_ablation.py task/geoand/outputs/YOUR_DEPTH_BATCH --depths 1 2 3 4 5 [--reference-dir task/geoand/outputs/PREV]
```

---

## 8. 重构注意事项(坑清单)

1. **评估口径有历史断层**:现行 = 最终权重 + dropout 关闭(Proposed 用最后一次采样地标;GAT/GIN 用固定 5 维字段);历史 gnnrecover = 最后一次训练 forward(dropout 开启)。历史 `gnnrecover/results.csv`(K=√n·log₂n/10≈86、lr=0.001、随机 one-hot 标识)与现行实验**不可直接配对比较**。旧批 `recovery_comparison_20260918_163642` 也已被 v2 协议取代(该批 2026-09-28 重构时删除;结论数值仍载于本节)。
2. **GPU 非确定性**:`cudnn.deterministic=True` 仍不能保证逐位一致(scatter_add);同配置跨批相对差实测 2–16%(uniform)/ <0.1%(bc_skip);深度消融的结构不变对照组曾出现单 fit dG 差 43 的极端案例。复现验收应看量级与排序,不应追求逐位。
3. **bc_skip/position_mlp/pgnn 的连通性硬约束**:`landmark_features` 遇非连通图直接抛错(显式策略:不删点/不欧氏填充/不改图)。clusters 的 E-ball 图 2 个分量 → tolerant 脚本的 failed_runs、五方法批的 unsupported(10 条)。重构时保留"显式失败或显式 unsupported",不要静默兜底。
4. **Proposed 的两个忠实复刻怪点**(写文档/重构时别"顺手修好",除非单独做消融):中心化矩阵 `H = I − 11ᵀ/n` 用 **n 而非地标数 m**;MDS 缩放用**特征值本身而非平方根**。另:其全对最短路在 CPU(scipy Dijkstra,~63 s),非纯 GPU 流水线。
5. **dG 的子集独立对齐**:`dG_train/dG_test` 各自独立做最优正交对齐,与"全局对齐后取子集残差"不同;可视化工具会重算并与记录值核对(容差 rtol 2e-4)。
6. **批产物依赖冻结快照**:历史批次用 `<批>/source_snapshot/` 与 `batch_config.yaml` 运行,改仓库代码**不影响**历史批复跑;同理,复现历史数字要用批内快照,而不是当前 HEAD。
7. **log1p 不一致**:BCSkip forward 对 2 个全局计数列 log1p;uniform/GAT/GIN 吃原始计数;P-GNN(structural)在组装时 log1p。比较输入口径时务必核对。
8. **"BC" 不是介数中心性**:downstream 的 B/C/BC = 方案 B(地标位置输入)+ 方案 C(多跳游走目标)。
9. **`task/geoand/scripts/test_percolation.py` 有 bug**:`datetime` 未导入,首轮写 JSON 即 NameError;且依赖 macOS 的 caffeicate/tmux。渗流实验无任何已保存结果。2026-09-28 重构:两文件已删除。
10. **命名规范(2026-09-28 起统一)**:内部键/CLI 值保持不变(`uniform`/`bc_skip`/`legacy`…,历史批次与 metrics.csv 均按内部键记录);报告、图表、文档中的展示名统一为下表。downstream 的 `ours`=SimpleScale 移植、`ours_uniform3`=Scale-GNN 3 层移植、`edge_lr004`=GeoAnD;`spectral score`(`pr`)不是标准 PageRank。
11. **adult 与 downstream_task 无关**:`geoand/data/adult.data` 只被主线 `generate_adult` 使用(早期草稿 `task/geoand/scripts/semi_adult.py` 已于 2026-09-28 删除);downstream 用的是 Cora/CiteSeer/PubMed/Photo。
12. **同分钟目录冲突**:批/数据集目录名含分钟级时间戳,冲突时加 `_2`、`_3` 后缀,旧结果永不覆盖。
13. **GPU 并行互踩**:2026-09-16 17:53 的 default 批 49/55 失败,疑似与并行的 bc_skip 批抢 GPU;批量调度时避免同卡并行,或用 tolerant 脚本 + failed_runs 审计。
14. **geometry_task 已删除**(2026-09-24):机制验证子包,删除前 CUDA 批仅 10/108。如需重做该实验,代码与协议在 git commit `0d97111`(`git checkout 0d97111 -- geometry_task/`);task/geoand/outputs/ 未被 git 跟踪,已不可恢复。

---

## 9. 关键数字的文件索引

| 数字                                    | 文件                                                                                                                                                    |
| --------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 五方法最终对比(dG_test 均值表)          | `task/geoand/outputs/recovery_structural5_lr002_20260920_174242/comparison.md`、`summary.csv`                                                                   |
| 五方法配对差/逐 case 胜率               | 同上批`paired_deltas.csv`、`all_metrics.csv`                                                                                                        |
| 五方法重建图与度量复核                  | 同上批`reconstruction_comparison/seed0/`(含 `metric_verification.csv`)                                                                              |
| 输入消融全表                            | `task/geoand/outputs/input_ablation_20260909_193545_*/summary.csv`、`comparison.md`                                                                             |
| 深度消融三批全表                        | `task/geoand/outputs/depth_{ablation,scaled,uniform}_*/depth_comparison.md`、`depth_summary.csv`                                                                |
| uniform 3 层选型依据                    | `docs/final_3layer_config.md`、`docs/depth_dropout_plan.md`                                                                                         |
| 主线架构对比(bc_skip/pgnn/position_mlp) | `task/geoand/outputs/model_comparison_final.csv`(交叉验证表)、`task/geoand/outputs/bc_skip_ablation_summary.csv`、各 `task/geoand/outputs/knn_eball_*/*/metrics.csv`                  |
| 复现波动校验                            | `task/geoand/outputs/rerun_20260917/uniform_vs_old.csv`、`bc_skip_vs_old.csv`(由 `task/geoand/scripts/compare_batches.py` 生成)                                             |
| **下游最终表(核心实验二)**        | `task/downstream_task/outputs/baselines_bce400_20260918/REPORT.md`(tuned 表,9 方法)+ `pgnn_bce400_20260920/REPORT.md`(PGNN 行 `pgnn_native_edge_e400`) |
| GeoAnD(lr/轮数选择依据)                 | `task/downstream_task/outputs/edge_bce_tuning_20260917/selection.json`(`selected: edge_lr004_e400`)                                                      |
| 下游基线轮(已删,结论在 §6.6a)          | (原 `verification_cuda/REPORT.md`,2026-09-28 删除)                                                                                |
| A/B/C 与 BC 第二轮                      | `task/downstream_task/IMPROVEMENT_RESULTS.md`、`BC_OPTIMIZATION_RESULTS.md`(abc_round1 输出已删;bc_round2 输出保留为 ICML 锚点与审计对象)              |
| 下游审计                                | `task/downstream_task/outputs/bc_round2_20260915/audit.json`                                                                                               |
| 图几何诊断(E-ball/KNN 度数等)           | 五方法批`graph_geometry_diagnostics_seed0.csv`                                                                                                        |
| 历史 GNN 对比(不可与现行配对)           | `gnnrecover/results.csv`(旧协议批 `recovery_comparison_20260918_163642` 已于 2026-09-28 激进清理删除)                                               |
| KNN vs E-ball 早期表(旧口径)            | `README.md` Experiment 1                                                                                                                              |

---

## 10. 2026-09-28 结构化重构记录

**原则**:仅做文件移动与导入机制替换,未改动任何训练逻辑、超参、随机性处理与协议常量;`task/downstream_task/` 内部(含其 sys.path 机制与 `data.py` 等 BC/common 源码)保持与历史批次逐字节一致(runner 的 `code_sha256` 冻结校验强制约束)。

**路径映射**:

| 旧                                                                       | 新                                                                                  |
| ------------------------------------------------------------------------ | ----------------------------------------------------------------------------------- |
| `src/main.py`                                                          | `geoand/cli.py`(CLI:`.venv/bin/python -m geoand.main`)                         |
| `src/compare_recovery.py`                                              | `geoand/compare_recovery.py`(CLI:`.venv/bin/python -m geoand.compare_recovery`) |
| `src/utils/model.py`                                                   | `geoand/models/` 包(第三轮拆分,见 §10.2)                                          |
| `src/utils/{datasets,position,pgnn,recovery,visualization,logging}.py` | `geoand/` 同名模块                                                                |
| `src/adult.data`                                                       | `geoand/data/adult.data`                                                          |
| (新增)                                                                   | `pyproject.toml`(可 `uv pip install -e .`;不安装时从仓库根以 `-m` 运行亦可)   |

**冻结快照机制适配**:`task/geoand/scripts/snapshot_experiment.py` 改为冻结 `geoand/`;批处理脚本以 `PYTHONPATH=<批>/source_snapshot python -m geoand.main` 执行冻结代码,与旧行为等价。历史批次的 `source_snapshot/` 不受影响,仍可独立复跑。

**同步删除**(git 历史可恢复):`geometry_task/`、渗流脚本、`task/geoand/scripts/{semi_adult,feature_analysis}.py`、`docs/*.orig` 与 4 个输出不存在的 render 脚本、`task/downstream_task/reference/`;outputs 激进清理见 §5/§9 注记。

**重构后验证**(2026-09-28,详见 `reproduction/README.md`):单元测试 64/64;产物审计重算 1,080 个 dG 与 120 份分类预测,与冻结参考表(`reproduction/reference_audit_20260928/`)逐项一致;几何冒烟(moon,n=100,K=12,30 地标,2 轮)10/10;下游冒烟(Cora seed0,GeoAnD,2 轮)审计通过。

### 10.1 2026-09-28 下游重构（第二轮）

**范围**:删除探索性实验组子包 `task/downstream_task/{pgnn_comparison,simplification}/`（git 历史可恢复）与其 outputs,及 `abc_round1_20260915`、`verification_cuda` 输出;保留引用链四批 `bc_round2_20260915`（ICML 锚点,edge 阶段默认 reference）→ `edge_bce_tuning_20260917` → `baselines_bce400_20260918` → `pgnn_bce400_20260920`（核心2+审计）。outputs 由 1.2G 减至 545M。

**oracle 迁移**:两个保留链子包的先例回归测试依赖被删子包——`simplification/core.py` → `edge_bce_tuning/historical_core.py`、`pgnn_comparison/core.py` → `pgnn_bce400/old_pgnn_core.py`,消费方测试路径同步更新。根目录 `*.py` 全部未动,`code_sha256` 冻结校验（16c94b2e…）保持不变。

**冻结文件遗留**:`task/downstream_task/test_protocol.py` 属冻结范围,其两个移植精确性测试仍加载重构前 `src/utils/model.py` 路径（必错）;等价测试已迁至 `port_checks/test_port_exactness.py`（加载 `geoand/models` 包,2/2 通过）。`reference/` 钉定作者代码经 `prepare_data.py --reference` 重新下载并入库（28K）,冻结的 provenance 存在性测试恢复通过。

**链复现验证（2026-09-28,Cora seed0,e400,三阶段全真预算）**:GeoAnD 重训（val_acc=0.7211,含 ICML 参照复用与冻结校验）→ 7 基线（9/9 审计通过）→ 原生 P-GNN;产物审计 1,080 dG + 120 预测与冻结参考表一致。

### 10.2 2026-09-28 目录结构重组(第三轮)

**布局**:两任务归入 `task/` —— `task/geoand/`(cli.py + models/ + training/ + evaluation/ + visualization/ + runtime/ + data/ + scripts/ + docs/ + tests/ + outputs/)与 `task/downstream_task/`(整体搬移,内部结构不变);根目录保留 pyproject.toml、README、configs/、gnnrecover/(溯源)、reproduction/(跨任务复现层)。

**geoand 拆分映射**(行为保持,仅移动/拆分):`main.py` → `cli.py`(参数与分发)+ `training/data.py`(图构建与特征)+ `training/loop.py`(三种训练循环);`models.py` → `models/{simple_scale,uniform_scale,position_mlp,bc_skip,pgnn,baselines}.py`(`Net/MLP/GraphSAGE/reconstruct` 四个死定义未迁移,git 历史可恢复);`recovery.py` → `models/baselines.py`(GAT/GIN/Net)+ `training/recovery.py`(Proposed 与训练);`position.py`+`stationary` → `training/features.py`;`dG` → `evaluation/metrics.py`;`moon` → `data/datasets.py`;`visualization.py` → `visualization/plots.py`+`runtime/process.py`;`logging.py` → `runtime/logging.py`(共享 logger 注入点);种子/设备 → `runtime/env.py`;快照 → `runtime/snapshot.py`。CLI 统一为 `python -m geoand.cli`(含 console script `geoand`);`compare_recovery` 协议与入口不变。

**冻结与复现不变量**:下游 `code_sha256`(16c94b2e…)不变(哈希只含文件名+字节,整目录搬移无影响);`port_checks` 改为导入 `geoand.models` 包;快照冻结改为 `task/geoand/**`;批处理脚本以 `PYTHONPATH=<快照>/task python -m geoand.cli` 执行冻结代码;默认 outputs 根改为 `task/geoand/outputs/`。

**本轮验证**(2026-09-28):单元测试 64/64;下游 code_hash 不变;快照冻结 374 文件且可从快照导入;run_knn_eball/schedule_core 干跑正常;产物审计 1,080 dG + 120 预测与冻结参考表逐行一致;几何冒烟(moon n=100 K=12 2 轮)10/10 且数值与上一布局逐位一致;下游三阶段 e400 链(Cora seed0)复跑通过。

### 10.3 2026-09-28 下游目录整理(第四轮,与 geoand 同构)

**布局**:`task/downstream_task/` → `cli.py`(薄分发:verify/chain/anchor/report)+ `data/`(graph.py)+ `models/`(encoders/icml2023/improvements/bc_optimization)+ `training/`(edge.py,重导出探针)+ `evaluation/`(probes.py)+ `runtime/`(integrity.py)+ `scripts/`(各轮入口/报告/锚点生成)+ `tests/`(含并入的 port_checks)+ `docs/`(各轮 PLAN/RESULTS 与图表)+ `outputs/`;三个协议子包位置不变。

**code_hash 重定义**:按相对路径+字节覆盖 cli/data/models/training/evaluation/runtime/scripts/tests(实验子包仍在其外,同旧语义)。重组必然改变该哈希——这是该校验的本意。

**ICML 锚点重建**:`scripts/make_icml_anchor.py` 以确定性库调用重建 `outputs/icml_anchor_20260928`(4 数据集×3 种子);**12/12 与 `bc_round2_20260915` 的 dataset.json/split/landmark_positions/icml2023(embedding+predictions+probes+details)全部逐位一致**,edge 阶段默认 reference 已指向新锚点,chain 各阶段间互验 `root_source_sha256` 不变。历史批次原样保留(记录旧布局哈希,属冻结证据)。附带修复:`edge_lr002@e200` 对已删除 simplification 批的历史回放改为显式降级记录;`test_protocol.py` 两个 `src/` 路径遗留测试改从 `geoand.models` 包加载(遗留清零)。

**验证**(2026-09-28):下游 7 个测试模块全部通过(test_protocol 7/7);锚点 12/12 逐位等价;e400 三阶段链(Cora seed0)以默认新锚点复跑通过。
