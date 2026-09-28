# 真实网络上的无节点属性下游验证

> **结构（2026-09-28 第四轮整理后）**：本目录按与 `task/geoand/` 相同的布局组织 —— `cli.py`（薄命令分发：verify/chain/anchor/report）、`data/`（graph.py + 数据集）、`models/`（encoders=ours 移植与 GNN 基线、icml2023、improvements/bc_optimization=历史 B/C/BC 方法）、`training/`（EdgeSampler/fit_encoder，重导出 linear_probes）、`evaluation/`（线性探针）、`runtime/`（write_json/code_hash/initialize_worker）、`scripts/`（各轮入口与报告）、`tests/`（含 port_checks 并入的移植精确性测试）、`docs/`（各轮 PLAN/RESULTS 与图表）、`outputs/`。三个协议子包 `edge_bce_tuning/ → baselines_bce400/ → pgnn_bce400/` 位置不变。
>
> **冻结校验与 ICML 锚点**：`runtime/integrity.code_hash()` 现按相对路径+字节覆盖新布局的共享库与工具（cli/data/models/training/evaluation/runtime/scripts/tests）。重组改变了该哈希，因此用 `scripts/make_icml_anchor.py` 以确定性库调用重建了 ICML 锚点 `outputs/icml_anchor_20260928`（12/12 数据集-种子与 `bc_round2_20260915` 的 dataset/split/landmark_positions/icml2023 全部产物**逐位一致**），`edge_bce_tuning` 的默认 reference 已指向它；chain 各阶段间仍互相校验 `root_source_sha256`。历史批次原样保留（其 config 记录的是旧布局哈希，属冻结证据）。`test_protocol.py` 的两个移植精确性测试已改从 `geoand.models` 包加载（旧 `src/` 路径遗留清零）。

## BC＋位置直连精简实验（2026-09-16）（历史轮，代码与输出已归档删除）

六组：去结构缩放、线性位置直连、二者组合、组合再删中间图层、仅位置MLP、仅边重构。
同500地标、8维输出、4数据集×3种子、固定100/200轮；新增144检查点，另24个原版引用。
仅按验证集的预声明容差筛选精简版本，不按测试分数选组；所有对照完整报告。
原版训练源码和旧输出不改写。方案见 git 历史（`simplification/PLAN.md`，2026-09-28 删除）；结论：验证集容差内选出 position_only（17,416 参数）。其实现 oracle 迁至 `edge_bce_tuning/historical_core.py`。

```bash
.venv/bin/python -B task/downstream_task/simplification/test_simplification.py
.venv/bin/python -B task/downstream_task/simplification/run_experiment.py --output task/downstream_task/outputs/simplification_20260916 --gpus 0 --detach
# 仅在配置、源码不变时恢复；已有部分轨迹会从头重播并验证检查点：
.venv/bin/python -B task/downstream_task/simplification/run_experiment.py --output task/downstream_task/outputs/simplification_20260916 --gpus 0 --resume --detach
```

输出目录中保存 `REPORT.md`、`summary.csv`、`selection.json`、`audit.json`；
完成必须以 `completion.json` 中168/168、0失败、audit_passed=true为准。

## P-GNN 新增对照（2026-09-15）（历史轮，代码与输出已归档删除）

对比固定的 `bc_skip_e200`，保留100轮检查点。直接使用ICML 2019 P-GNN官方架构，
同时报告原生K维边目标、原生K维边＋游走目标、8维适配边＋游走目标；不是原论文任务的逐分数复现。
4数据集×3种子×3条新增轨迹×2检查点=72项；另24项BC旧结果经重新核对后复用，旧结果不覆盖。
原生K随图规模为121/121/196/144，不能将原生P-GNN误标为8维。

子包 `pgnn_comparison/` 已删除（git 历史可恢复）；其实现 oracle 迁至 `pgnn_bce400/old_pgnn_core.py`，正式输出 `task/geoand/outputs/pgnn_comparison_20260915/` 已删除，结论保留于本节文字。

```bash
.venv/bin/python -B task/downstream_task/pgnn_comparison/test_pgnn.py
.venv/bin/python -B task/downstream_task/pgnn_comparison/run_experiment.py --output task/downstream_task/outputs/pgnn_comparison_20260915 --gpus 0 --detach
# 相同代码、参数下恢复；部分轨迹从头重播并校验已有检查点：
.venv/bin/python -B task/downstream_task/pgnn_comparison/run_experiment.py --output task/downstream_task/outputs/pgnn_comparison_20260915 --gpus 0 --resume --detach
# 运行中也可生成当前部分结果表：
.venv/bin/python -B task/downstream_task/pgnn_comparison/report_results.py task/downstream_task/outputs/pgnn_comparison_20260915
```

完成标志为 `completion.json` 中96/96、failure_count=0、audit_passed=true，不能只凭启动日志认定完成。

## B+C 第二轮优化（2026-09-15）

位置直连、地标距离向量重构、方差/去相关约束及位置直连+重构组合，另设无缩放和MLP对照。
7条学习轨迹各训练200轮，固定保存100/200轮；4数据集×3种子共168个学习检查点，另有12个ICML参照。
主比较使用同200轮的原BC，避免把训练预算增加当作结构创新。详见 [BC_OPTIMIZATION_PLAN.md](docs/BC_OPTIMIZATION_PLAN.md)。

已完成180/180，失败0；[结果与审计](docs/BC_OPTIMIZATION_RESULTS.md)。验证集选出的`bc_skip_e200`在Cora/PubMed/Photo各3/3次超过ICML，CiteSeer仍落后；相同100轮和200轮下均12/12次优于原BC。

```bash
.venv/bin/python -B task/downstream_task/test_bc_optimization.py
.venv/bin/python -B task/downstream_task/run_bc_optimization.py --output task/downstream_task/outputs/bc_round2_20260915 --detach
# 保持相同代码与设置续跑；部分轨迹从头确定性重播并验证已存在检查点：
.venv/bin/python -B task/downstream_task/run_bc_optimization.py --output task/downstream_task/outputs/bc_round2_20260915 --resume --detach
```

日志、源码快照、配置、100/200轮模型和表示均保存；最终报告包含全部组别、验证集候选排序及配对差值。
距离重构的目标只是当前输入中的图最短路向量，不涉及被排除的D方案或ICML嵌入。

## A/B/C 改进实验（2026-09-15）

已批准的 A（稳定缩放残差）、B（地标位置）、C（多跳目标）、B+C 及三个位置对照，
使用独立入口；具体组别、预算和判定规则见 [IMPROVEMENT_PLAN.md](docs/IMPROVEMENT_PLAN.md)。
所有输出均为8维；D不参与。同期包含五个历史方法参照，四数据集三种子共144项。

本轮已完成144/144、失败0，见 [IMPROVEMENT_RESULTS.md](docs/IMPROVEMENT_RESULTS.md)。
B+C 在全部12个数据集—种子组合上优于旧 Ours 和 uniform3；仅在 PubMed 上测试均值略高于 ICML（+0.33个百分点），尚不能宣称稳定超越。
本轮在训练前指定标准化、验证集选C的LR为主指标；下文历史实验的“主表/补充表”称谓不改变本轮判据。

```bash
.venv/bin/python -B task/downstream_task/test_improvements.py
.venv/bin/python -B task/downstream_task/run_improvements.py --output task/downstream_task/outputs/abc_round1_20260915 --detach
# 如已完成项存在，保持相同代码和设置续跑：
.venv/bin/python -B task/downstream_task/run_improvements.py --output task/downstream_task/outputs/abc_round1_20260915 --resume --detach
```

默认每张A100一个进程，GPU编号0/1/2/3；可用 `--gpus` 指定设备。
`--detach` 启动独立进程，持久日志为 `run.log`，进程信息为 `launch.json`；
进度由每项JSON产物核查，最终 `completion.json` / `failures.json` / `REPORT.md` 指示完成情况。
联合目标的每轮正对数量与边重构参照相同，一半分配给边、一半给游走。
第一轮配置固定，不依据测试分数修改；当前报告中的数据集胜负只代表固定划分三次运行。

所有新增代码、数据、作者参考实现和运行输出均位于本目录；不修改现有 `src/`、`gnnrecover/` 等代码。（注：主线 `src/` 已于 2026-09-28 重构更名为 `geoand/` 包；本目录源码未随之改动，与历史批次逐字节一致。）

## 与 ICML 2023 对齐的部分

依据作者 [`accuracy_of_recovered_features.py`](https://github.com/joisino/gnnrecover/blob/main/accuracy_of_recovered_features.py) 和 `util.py`：

1. 使用 Cora、CiteSeer、PubMed、Coauthor CS/Physics、Amazon Computers/Photo 的真实关系边。
2. 取最大连通分量，删除原始节点属性，保留对应类别和划分。
3. Planetoid 使用原始公开划分过滤后的节点；其他数据每类 20 个训练节点、30 个验证节点、其余测试，`random_state=0`。
4. ICML 恢复使用 500 个地标、8 维表示，不使用分类标签。
5. 冻结表示，再训练 `LogisticRegression(C=1, max_iter=1000, random_state=0)`，报告测试 Accuracy / Macro-F1。

**本实验没有端到端节点分类；所有类别监督只用于线性分类器。** 全图结构可见属于传导式节点分类。测试节点的类别不参与编码器、分类器训练或超参数选择。

## 方法与对比边界

| 方法 | 表示生成 | 输入/监督 |
|---|---|---|
| icml2023 | 作者的最短路、地标谱分解、最近地标映射 | 只有图；无需训练 |
| paper_input_lr | 作者的 `[度数, n, 地标指示]` | 只有图和随机地标身份，直接接 LR |
| structural_lr | `[平均度, n, 中心性, 度数, 聚类系数]` | 三个统计量标准化，直接接 LR |
| gcn / gat / gin / sage / pna | 相同目标训练的 3 层图自编码器 | 与 ours 相同的五个结构派生字段；无类别监督 |
| ours | 原生 GraphSAGE_SimpleScale 的独立移植 | 两个主干输入 + 三个缩放输入；输出由 2 维改为 8 维 |
| ours_uniform3 | `configs/depth_dropout.yaml` 选出的三层 GraphSAGE_UniformScale | 完整五维首层输入；三层各有独立缩放和 Dropout；输出改为 8 维 |

**普通 GNN 和 ours 的预训练是本项目的适配，不是原论文第 5.2 节的训练算法。** 原论文这部分用构造式恢复，不需要训练一个任意的 GNN；可学习编码器则必须明确训练信号。本实验采用统一的正边/非边内积二分类目标：正负比 1:1、Adam、固定 100 轮、lr=0.002、梯度范数裁剪 1，不通过分类标签选择编码器检查点。

历史方法保持原来的 128、128、64 三层宽度和 `64→32→8` 输出头，LeakyReLU 斜率 0.01、前两层 dropout 0.3。`ours_uniform3` 严格移植当前选定结构：三个完整的 128 维 GraphSAGE 块，每块都有 `Linear(3,128)` 缩放和 Dropout(0.3)，再接 `128→64→32→8` 逐节点输出头。PNA 使用 mean/min/max/std 和 identity/amplification/attenuation。参数量不同，结果中明确记录；没有声称参数量严格相等。

`ours` 保留原实现的参数初始化、乘法缩放和前向计算；维度设为 2 时与原模型逐参数、逐输出一致，由测试验证。普通 GraphSAGE 获得相同三个结构统计量的拼接输入，作为重要的信息量对照。所有学习模型都没有外部属性或可学习节点 ID。

这也保留了原生 ours 的限制：它没有地标身份输入，而 ICML 的构造式方法利用地标及全局距离。因此效果差异不能只归因于缩放公式。本实验不从 Moon 直接迁移，也不把 ICML 的结果当作伪标签训练 ours。

## 作者实现的数值细节

- 下游脚本先构造行随机矩阵再调用 `stationary()`。在最大连通的无向图上，平稳向量精确等于 `n * degree / sum(degree)`，本实现用此公式避免特征值求解器的随机误差。
- 保留作者双向边重复叠加、`degree` 计入入度和出度、四次方根缩放、`H=I-11ᵀ/n`、特征值直接相乘（不取平方根）及最近地标扩展。未擅自换成标准 MDS 或 Nyström 延拓。
- 原作者只在整个七数据集循环之前设置一次随机种子。本项目为每个数据集独立设置运行种子，便于配对比较与恢复运行；因此不能承诺逐数字复制论文表 1。
- 原生 ours 的 `stationary()` 在未行归一化邻接矩阵上使用，实际对应邻接特征向量中心性。本目录保持这个描述量，明确命名为 `adjacency_eigenvector_centrality`；它与 ICML 基线的随机游走平稳分布不混用。
- 三角形/聚类系数使用稀疏图计算，不建立整个 N×N 稠密矩阵。只有作者的地标距离矩阵为 500×N。

## 运行

以下命令在项目 `graph-decoding` 根目录执行，使用已经存在的 Python 环境：

```bash
# 下载与处理；作者源码固定到一个 Git commit，并记录 SHA256。
.venv/bin/python task/downstream_task/prepare_data.py --datasets Cora CiteSeer PubMed Photo --reference

# 验证移植与实验协议。
.venv/bin/python task/downstream_task/test_protocol.py

# 完整的四数据集、三个种子、十组方法冻结表示对比（含新 uniform3 组）。
.venv/bin/python task/downstream_task/run.py --datasets Cora CiteSeer PubMed Photo --seeds 0 1 2 --epochs 100 --jobs 3 --threads 1 --output task/downstream_task/outputs/verification

# 在相同代码与参数下恢复中断运行。
.venv/bin/python task/downstream_task/run.py --datasets Cora CiteSeer PubMed Photo --seeds 0 1 2 --epochs 100 --jobs 3 --threads 1 --output task/downstream_task/outputs/verification --resume

# 扩展至论文全部七个数据集。
.venv/bin/python task/downstream_task/prepare_data.py --datasets Cora CiteSeer PubMed CS Physics Computers Photo
.venv/bin/python task/downstream_task/run.py --datasets Cora CiteSeer PubMed CS Physics Computers Photo --seeds 0 1 2 --jobs 3 --threads 1 --output task/downstream_task/outputs/all_seven

# 仅重建已有结果报告，不训练。
.venv/bin/python task/downstream_task/report.py task/downstream_task/outputs/verification
```

默认 CPU，CUDA 可用时指定 `--device cuda`；单 GPU 建议 `--jobs 1`。`--jobs` 是独立实验进程数，`--threads` 是每个进程的 CPU 线程数。

本机沙箱内不可见 GPU，主机上有 A100。正式 CUDA 运行可使用以下命令；`DOWNSTREAM_GPU` 指定物理 GPU 编号，脚本同时设置 CUDA 确定性计算所需的 CUBLAS 参数：

```bash
DOWNSTREAM_GPU=3 bash task/downstream_task/run_cuda.sh --datasets Cora CiteSeer PubMed Photo --seeds 0 1 2 --epochs 100 --jobs 1 --threads 1 --output task/downstream_task/outputs/verification_cuda
```

CPU 中断批次 `task/geoand/outputs/verification/` 与 GPU 正式批次 `task/geoand/outputs/verification_cuda/` 分开保留，不混合汇总。

工作进程启用 PyTorch 确定性算法。正式 CPU 验证使用每进程单线程，减少并行浮点归约导致的运行差异；不同软件/硬件版本仍不保证逐位相同。

原始公开数据包包含属性文件，但准备阶段丢弃属性，`data/prepared/` 中不存储原始属性。编码器只接收 `GraphInputs`，该类型没有标签字段。原始标签单独传给线性评估函数。

## 结果与解释

每次实验目录包含：

- `config.json`、`environment.json`：参数、代码指纹和环境。
- `source/`：本次运行的代码快照，便于追溯。
- `REPORT.md`、`summary.csv`、`accuracy.png/pdf`：完整性、指标及均值±样本标准差。
- 每个数据集/种子/方法的 JSON：训练损失、时间、参数量、类别监督使用情况、分类器是否收敛。
- `.pt`：学习编码器权重；`*_embeddings.npz`：冻结表示及两种分类器预测。
- `evaluation_split.npz`：评价标签与训练/验证/测试掩码，供审查协议。

报告包含两套分类器设置，分别列出，不混合取最优：

1. **作者设置（主表）**：原始表示，C=1，max_iter=1000，不标准化。
2. **尺度控制（补充表）**：仅训练节点拟合 StandardScaler；C 在 0.01/0.1/1/10/100 中仅用验证准确率选择；同分取较小 C；测试标签仅评价最后选定的分类器。

两个表的编码器和表示完全相同。保留作者设置中的未收敛警告，因为大常数输入和不同表示尺度可能影响 LR。补充表控制这种影响；不能把补充表分数标成作者原始实验分数。

划分固定，多个种子改变初始化、负采样和地标。这里的标准差是固定划分下的运行波动，不是跨随机划分的泛化置信区间。固定训练预算用于初步效果验证，不代表各架构经过充分调参的最优性能。分类提升只说明表示有预测价值，不证明恢复了真实几何坐标。
