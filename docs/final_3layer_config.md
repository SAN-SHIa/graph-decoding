# 最终默认配置：三层 Uniform GraphSAGE

更新日期：2026-09-14。

## 最终选择

项目默认模型固定为三层 `GraphSAGE_UniformScale`：

```text
节点五维输入
[全局平均度, 节点数, 标准化平稳分布, 标准化节点度, 标准化聚类系数]
  ↓
Block 1: SAGEConv(5,128)
         × [1 + Linear₁(结构三维, 128)]
         → LeakyReLU → Dropout(0.3)
  ↓
Block 2: SAGEConv(128,128)
         × [1 + Linear₂(结构三维, 128)]
         → LeakyReLU → Dropout(0.3)
  ↓
Block 3: SAGEConv(128,128)
         × [1 + Linear₃(结构三维, 128)]
         → LeakyReLU → Dropout(0.3)
  ↓
逐节点输出头: Linear(128,64) → LeakyReLU
              → Linear(64,32) → LeakyReLU
              → Linear(32,2)
```

每个图块都有独立的三维结构缩放分支和一处 dropout。输出头不包含消息传递、缩放或 dropout。模型共有 79,138 个可训练参数。

全局二维在同一张图的所有节点上相同；结构三维随节点变化。第一层接收完整五维输入，每层缩放分支只接收结构三维。

## 固定 YAML

`configs/default.yaml` 是项目默认入口，`configs/depth_dropout.yaml` 保留为已完成深度实验及其复现入口。两者的模型设置现已对齐：

```yaml
model:
  architecture: uniform
  input_features: global_local
  num_layers: 3
  scale_extra_layers: true
  dropout_p: 0.3
  dropout_extra_layers: true
```

其余固定训练条件：

- 请求节点数 5000；Grid 实际 4900，Adult 实际 2490。
- 训练节点比例 0.7；held-out 比例 0.3。
- Adam，学习率 0.002，训练 100 epochs。
- E-ball：距离分位数 5.0，半径缩放 2.7。
- KNN 的 K 由 `run_knn_eball.sh` 按数据集传入。
- 默认单次运行种子为 0；批处理脚本默认运行种子 0–4。
- 同时记录 `dG_all`、`dG_train` 和 `dG_test`，最终评估关闭 dropout。

## 选择三层的依据

完整实验评估了 1、2、3、4、5、6、8、10 层，共 11 个数据集、两种构图方法和五个随机种子，总计 880 次训练。

| 比较项 | 3 层 | 4 层 |
|---|---:|---:|
| 22 个数据集/构图条件中的最低 held-out 均值次数 | 7 | 7 |
| 平均层数排名 | 2.64 | 2.41 |
| 22 个条件的 held-out 变异系数均值 | 0.409 | 0.415 |
| 可训练参数 | 79,138 | 112,546 |
| 单次纯训练平均时间 | 3.63 s | 5.30 s |

三层与四层的最低均值次数相同。四层平均排名略高，但逐种子结果没有形成稳定优势；三层少 29.7% 参数，平均训练时间少约 31.5%。KNN 上三层在 11 个数据集中取得 5 次最低均值，因此更适合作为跨数据集、跨构图方式的统一默认值。

在有竞争力的深度中，三层跨种子稳定性较好：其22个条件的变异系数均值为0.409，低于5、6、8、10层的0.544、0.513、0.588、0.632，并与四层的0.415接近。1层的变异系数更低，但它在22个条件中从未最优，属于稳定地停留在高误差区域。

all-node 与 held-out 的最佳深度在 22/22 个条件中一致。held-out 相对 all-node 的误差差值中位数为 +0.65%，绝对相对差值中位数约 0.98%；该模型选择不是由评估节点集合造成的。

三层并非每个数据集的绝对最优。主要使用 E-ball 且允许按数据集调参时，四层仍值得单独验证；Moon、Ring 等数据集也出现了更深模型最低的情况。

## 使用方式

运行当前默认单数据集配置：

```bash
cd /home/lirq/yanglei/graph-decoding
.venv/bin/python src/main.py --config configs/default.yaml
```

按固定三层模型运行 11 个数据集、五个种子和两种构图方法：

```bash
GPU=0 bash run_knn_eball.sh --no-viz
```

复现完整深度消融：

```bash
GPU=0 bash run_knn_eball.sh --config configs/depth_dropout.yaml \
  --compare-depths 1 2 3 4 5 6 8 10 --no-viz
```

命令行参数仍可显式覆盖 YAML，以便继续做消融。旧版模型必须显式指定 `--architecture legacy`。

## 结果与复现材料

完整结果目录：`outputs/depth_uniform_20260913_095927_20260913_0959/`。

该目录保存 880 次指标、五种子汇总、all-node/held-out 图、批次配置及冻结源码。历史批次继续使用目录中的 `batch_config.yaml` 和 `source_snapshot/`，不会受到当前默认 YAML 更新的影响。
