# 真实网络上的无节点属性下游验证

所有新增代码、数据、作者参考实现和运行输出均位于本目录；不修改现有 `src/`、`gnnrecover/` 等代码。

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
.venv/bin/python downstream_task/prepare_data.py --datasets Cora CiteSeer PubMed Photo --reference

# 验证移植与实验协议。
.venv/bin/python downstream_task/test_protocol.py

# 完整的四数据集、三个种子、十组方法冻结表示对比（含新 uniform3 组）。
.venv/bin/python downstream_task/run.py --datasets Cora CiteSeer PubMed Photo --seeds 0 1 2 --epochs 100 --jobs 3 --threads 1 --output downstream_task/outputs/verification

# 在相同代码与参数下恢复中断运行。
.venv/bin/python downstream_task/run.py --datasets Cora CiteSeer PubMed Photo --seeds 0 1 2 --epochs 100 --jobs 3 --threads 1 --output downstream_task/outputs/verification --resume

# 扩展至论文全部七个数据集。
.venv/bin/python downstream_task/prepare_data.py --datasets Cora CiteSeer PubMed CS Physics Computers Photo
.venv/bin/python downstream_task/run.py --datasets Cora CiteSeer PubMed CS Physics Computers Photo --seeds 0 1 2 --jobs 3 --threads 1 --output downstream_task/outputs/all_seven

# 仅重建已有结果报告，不训练。
.venv/bin/python downstream_task/report.py downstream_task/outputs/verification
```

默认 CPU，CUDA 可用时指定 `--device cuda`；单 GPU 建议 `--jobs 1`。`--jobs` 是独立实验进程数，`--threads` 是每个进程的 CPU 线程数。

本机沙箱内不可见 GPU，主机上有 A100。正式 CUDA 运行可使用以下命令；`DOWNSTREAM_GPU` 指定物理 GPU 编号，脚本同时设置 CUDA 确定性计算所需的 CUBLAS 参数：

```bash
DOWNSTREAM_GPU=3 bash downstream_task/run_cuda.sh --datasets Cora CiteSeer PubMed Photo --seeds 0 1 2 --epochs 100 --jobs 1 --threads 1 --output downstream_task/outputs/verification_cuda
```

CPU 中断批次 `outputs/verification/` 与 GPU 正式批次 `outputs/verification_cuda/` 分开保留，不混合汇总。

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
