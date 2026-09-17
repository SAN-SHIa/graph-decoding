# 启动前验证记录（2026-09-15）

- 新增单元测试7/7通过：官方锚点采样及维数、等距选择、精确距离权重、官方前向及梯度、适配版公共初始化、训练预算/维数、检查点RNG隔离、无标签接口。
- 原下游19/19测试通过；原训练源码哈希仍为
  `16c94b2e282f6568be188e78490c1b69a266c3c86150b501b3cc6a359b6bfbc8`。
  正式运行入口还会与旧config.json中的完整哈希做硬性相等检查。
- CPU Cora、seed0、3变体×1/2轮，共6/6检查点完成，audit.passed=true；这只是冒烟，不作为正式成绩。
- GPU0 Cora/PubMed、seed0、3变体×1/2轮，共12/12检查点完成，audit.passed=true。
  PubMed峰值分配约5.70 GiB；Cora约0.51 GiB。
- 独立预检：旧BC+位置直连的4数据集×3种子×100/200轮=24项全部重新计算两套LR，
  图哈希、标签、划分、预测、完整probes字典均与原记录相同。
- 不以冒烟测试分数修改正式超参数；正式三组均按PLAN.md固定设置运行。

可核查的机器输出：

- `../outputs/pgnn_cpu_smoke_20260915/completion.json` / `audit.json`
- `../outputs/pgnn_smoke_20260915/completion.json` / `audit.json`
- 正式目录 `../outputs/pgnn_comparison_20260915` 的config/source/PLAN.md保留启动时快照。

正式结果只有在completion.json显示96/96、failure_count=0、audit_passed=true时才能称为完成。
