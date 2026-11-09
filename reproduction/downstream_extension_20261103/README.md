# 七数据集节点分类对比

已完成：新增90/90项、0失败、阶段审计通过；合并后210份预测重算核验通过。
完整 Accuracy / Macro-F1 表见 [`RESULTS.md`](RESULTS.md)。GeoAnD 在新增三个数据集
两项指标的均值均最高；合并七数据集后，六个数据集均值最高，CiteSeer 仍低于 ICML 2023。

扩展用户提供的 Accuracy 表：新增 Amazon Computers、Coauthor CS、Coauthor Physics。
固定原协议，不根据新增测试集分数调参。三个运行种子 0/1/2，固定数据划分 seed=0；
每类20个训练、30个验证节点，其余测试；使用最大连通分量，删除原始节点属性。
九种学习模型 Adam lr=0.004、400轮、正边/非边1:1、正边预算最多50,000；
ICML 2023 为构造式恢复。GeoAnD 和 ICML 使用500地标，8维表示。
PGNN 使用官方原生输出维数 floor(log2(N))²，其余方法8维。
冻结表示后，仅训练节点拟合 StandardScaler，验证集从0.01/0.1/1/10/100选择LR的C。
主报告为 tuned 测试 Accuracy / Macro-F1，均值±样本标准差（ddof=1）。
这不是使用原始节点属性的端到端监督GNN比较，也不属于相同输入或相同计算成本的消融。

在仓库根目录运行：

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python -u \
  task/downstream_task/scripts/make_icml_anchor.py \
  --output task/downstream_task/outputs/extension7_icml_20261103 \
  --datasets Computers CS Physics --seeds 0 1 2
bash reproduction/downstream_extension_20261103/run.sh
```

锚点命令要求全新的输出目录，仅运行一次；训练入口可重启，自动以相同配置续跑。
使用 GPU 1、3，一卡一训练进程。三个阶段分别为18、81、90项，后续阶段核验前序结果。
每阶段保存源码、配置、模型、表示、预测及审计；最终分析重新计算210份预测的指标，
将新增90项与原四数据集120项合并。原四数据集引用原始产物，不声称本轮重训。

最终产物：`task/downstream_task/outputs/extension7_comparison_20261103/`，包含
`REPORT.md`、`summary.csv`、`per_seed.csv`、`paired_deltas.csv` 和 `audit.json`。
`audit.json` 的 passed=true、prediction_checks=210，并且新实验 completion.json
的 completed=expected=90、failure_count=0、audit_passed=true 才代表完成。
