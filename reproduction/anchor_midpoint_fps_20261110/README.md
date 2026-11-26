# Midpoint FPS

每轮选择距离现有锚点集最远的候选节点，沿通向最近锚点的最短路径
回退 `floor(d/2)` 跳，再将该中点加入集合。奇数距离时选靠近候选点的一侧；
1 跳时不回退。所有并列按 seed 随机排列决定，选点不使用坐标或标签。

实验协议见 [PLAN.md](PLAN.md)。旧的共享模型、默认锚点策略和历史结果保持不变。
本实验复用以前 FPS 比较的图及 60/10/30 划分，统一输入列顺序后重新训练三个方法，
因此不要直接用旧 FPS 指标充当本实验基线。

```bash
.venv/bin/python -B reproduction/anchor_midpoint_fps_20261110/test_protocol.py
.venv/bin/python -B -u reproduction/anchor_midpoint_fps_20261110/run.py \
  --output task/geoand/outputs/anchor_midpoint_fps_20261110 --gpus 0 1
.venv/bin/python -B reproduction/anchor_midpoint_fps_20261110/render.py \
  task/geoand/outputs/anchor_midpoint_fps_20261110
```

相同源码/配置的断点续跑加 `--resume`。最终须 completion.json 中
completed=expected=180、audit_passed=true、failure_count=0、smoke=false。
小预算只测试覆盖；恢复训练为500锚点、100轮。

每个模型包含位置输入、原始跳数、选择顺序与规范化列顺序、完整最短路径回退记录、
模型权重、训练损失、预测、指标与审计。总表：REPORT.md、summary.csv、per_seed.csv、
paired_deltas.csv、coverage.csv、coverage_summary.csv；可视化后另有
coverage_paired.csv、anchor_overlap.csv 和 overview.png/pdf/svg。

完成结果见 [RESULTS.md](RESULTS.md)：180/180、0失败、审计通过。
中点 FPS 在32锚点的adult/E-ball覆盖上有局部改善；500锚点测试dG相对普通FPS
的条件均值比几何平均为1.024579（高2.46%），相对Random约持平。
