# P-GNN 与已选定 BC+位置直连的对照协议

本协议在查看任何新增正式测试结果前固定；日期 2026-09-15。

## 来源与界限

- You, Ying, Leskovec, **Position-aware Graph Neural Networks**, ICML 2019:
  https://proceedings.mlr.press/v97/you19b.html
- 官方实现 https://github.com/JiaxuanYou/P-GNN ，提交
  `74a7d3ed4af435d74dccc7bb8751d3f1789c5bce`；源码、MIT许可证保存在 `../pgnn_reference/`。
- 直接调用该提交的 `PGNN`，不把普通地标MLP称为P-GNN。
- 这是**官方P-GNN架构在当前无属性、无类别监督、冻结表示节点分类协议下的适配对照**，不是论文原任务/指标的完整复现。

## 固定比较

| 标识 | 编码器 | 输出维度 | 训练目标 |
|---|---|---|---|
| pgnn_native_edge | 官方两层P-GNN | K | 边重构，接近作者内积BCE目标 |
| pgnn_native_bc | 同一官方两层P-GNN | K | 与BC相同的边＋游走目标 |
| pgnn_8d_bc | 同一P-GNN＋可学习Linear(K,8)＋L2归一化 | 8 | 与BC相同的边＋游走目标 |
| bc_skip | 前一轮验证集已选定的方法，不再调整 | 8 | 原边＋游走目标 |

`pgnn_native_edge` 是原生架构/边目标参考，`pgnn_native_bc` 控制训练目标差异，
`pgnn_8d_bc` 是明确标注的8维适配对照，不能用它单独代表原论文P-GNN。
全部报告，不能在测试集上挑表现最差的P-GNN版本作为结论。

## 数据与网络

- Cora、CiteSeer、PubMed、Photo；原最大连通分量、split_seed=0；种子0/1/2。
- 输入相同的5维图结构统计：log1p后的两个全图常数＋三个标准化结构量。
- 不用原始属性、真实坐标、ICML嵌入或类别标签训练编码器；全图可见为传导式设置。
- 原生P-GNN：feature_pre=True，feature_dim=hidden_dim=output_dim=32，layer_num=2，dropout=True（0.5），可学习距离变换，最终行L2归一化，全部直接使用官方类。
- 注意官方output_dim=32不是最终表示维度。K=floor(log2(N))²，因为官方preselect_anchor调用c=1。
  Cora/CiteSeer K=121，PubMed K=196，Photo K=144。
- 每尺度重复m=floor(log2(N))次，尺度i的集合大小floor(N/2^(i+1))。
  调用官方get_random_anchorset(c=1)，局部固定NumPy随机流；不保留官方preselect_anchor中不被模型使用的额外随机抽样。
- 采用官方支持的 `--permute_no` 语义：每次运行固定一组锚点集，使冻结表示有固定坐标系，三个P-GNN变体共用。
  这与官方默认每轮重采样不同，须披露，不声称默认配置复现。
- 精确无权图跳数，距离权重1/(d+1)，每集合选择最近节点，等距时选择集合顺序中首个。
  多源BFS替代N×N全对距离存储；测试须核对官方get_dist_max输出（含等距情况）。
- BC沿用500单节点地标；P-GNN原生锚点集合机制不同，不强制两者都用500个单节点地标。

## 训练、评估与复用

- 每条轨迹200轮，同轨迹保存100/200轮；不按标签挑编码器检查点。
- 统一Adam lr=0.002、weight_decay=0、clipnorm=1，Q=min(50000,无向边数)，负例比例1。
- edge版本Q个边正例；bc版本floor(Q/2)个边正例，其余为2/4/8步游走正例，配独立线性游走解码头。
- 这统一了预算而非复刻官方lr=0.01、weight_decay=0.0005、2001轮及其原任务设置；不声称充分调参后的P-GNN上限。
- 同轮数不等于同FLOPs、参数量或墙钟时间；原生K维与BC8维不是等维比较，单独标注维度与参数。
- 两套原有linear_probes：author=原值C1；tuned=训练节点拟合StandardScaler、验证集选C。
  主指标tuned测试Accuracy，辅以Macro-F1；所有方法都报告两套评估，不混用。
- P-GNN模型内L2归一化与最终探针StandardScaler是两回事，author仍保留前者。
- BC的24项100/200轮结果复用 `outputs/bc_round2_20260915`；每项核对图哈希、标签及划分、有限8维嵌入，重算两套探针并核对预测和分数。
  不重训已冻结的方法，不覆盖旧结果；记录来源文件SHA256。
- 正式新增36条P-GNN轨迹、72个检查点，另24个已审计BC引用；总96个比较条目。
- 输出配置、源码快照、环境、锚点缓存、权重、完整loss轨迹、嵌入、预测、均值/样本标准差、逐种子配对差。
- 失败或缺失不得算作完成；仅已见数据集/固定划分/三个种子的开发性比较，不宣称独立泛化证据。

## 验证要求

锚点采样与官方一致；最近地标和距离权重与官方全对距离算法一致；直接官方前向一致；
8维适配形状、有限梯度；训练预算、快照RNG隔离、无标签接口；真实图GPU小规模冒烟；
正式结果完整性、嵌入/分数/预测重新核算、BC引用一致性。
