# GeoAnD：随机锚点 vs FPS（2026-10-28）

用户要求新增对照，检查最远点采样与当前随机锚点的效果差异。本轮限定为下游节点分类，保持当前保存版本cf7af05的模型/训练/探针实现，不恢复已stash的其他实验代码。

- 四图Cora/CiteSeer/PubMed/Photo，最大连通分量，丢弃原始属性；使用当前prepared缓存和split_seed=0。编码器仅使用全图拓扑和派生字段，无类别或坐标监督。
- 每图seed0/1/2，random/fps两组，各500锚点，全部重新训练，共24fits。anchor_seed和init_seed分别记录，本轮均取对应seed；两个独立RNG域，选点不得消费训练RNG。两组共同初始化SHA256须相同，采样器使用相同seed+7103。
- Random严格调用当前landmark_positions。FPS使用无权无向图最短路，每次选到最近已有锚点距离最大的非锚点。初始点等于同seed Random首个锚点；距离平分按该seed随机排列顺序处理。固定集合及其选择顺序，训练中不重采样。不用标签/真实坐标选点。
- FPS保存所有锚点和对应原始跳数；random/fps均采用相同log1p、全图列均值/总体标准差+1e-9、float32转换。Random数值须与当前公共函数逐元素相同。
- 使用未修改的edge_bce_tuning.core.fit('edge_lr004')：SkipLandmarkEncoder，8维输出，500→32位置投影，结构门控+位置Skip，Adam=.004，400轮，wd=0，clip=1，正边最多50000，负样本1:1，纯边BCE。固定最终轮，没有类别检查点选择。GPU1/2各一独立进程；CPU负责图/最短路预处理和原探针。
- 统一linear_probes，主口径tuned（训练节点拟合StandardScaler，验证Accuracy选择C=.01/.1/1/10/100，同分取小）；author为原始表示C=1。两者独立报告，不混合择优。保留验证和测试Accuracy/Macro-F1、选择C及收敛情况。
- FPS-minus-Random逐seed配对差、均值及样本SD、胜/平/负；同时报告覆盖最大/平均跳数、输入预处理/训练成本。覆盖改善不等于类别准确率改善。固定划分3seed不代表统计显著性或跨划分泛化。不按测试结果继续搜索策略/预算。
- 保存源码快照、config/environment、图/划分/字段哈希、初始化哈希、raw hops/归一化位置、锚点、checkpoint、表示/预测、完整训练轨迹与文件哈希。锁防并发覆盖，resume要求同源同配置，只跳过哈希完好的完成项。
- 验收：completion.json completed=expected=24、failure_count=0、audit_passed=true；独立从图重算FPS贪心序列及全部最短路，重放24份checkpoint前向、48次probe并核验预测和指标，初始化同seed一致。smoke仅验证流程，不进入正式表。

入口（仓库根）：
```
.venv/bin/python -B reproduction/anchor_fps_20261028/test_protocol.py
.venv/bin/python -B reproduction/anchor_fps_20261028/run.py --output task/downstream_task/outputs/anchor_fps_20261028 --gpus 1 2 --detach
```
恢复加--resume；最终REPORT.md、summary.csv、paired_deltas.csv和audit.json均在独立输出目录。
