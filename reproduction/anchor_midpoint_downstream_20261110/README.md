# 下游分类：Random / FPS / Midpoint FPS

补充用户的四数据集500锚点Accuracy表，协议见 [PLAN.md](PLAN.md)。
入口复用未改动的边BCE训练器及分类探针；沿用原FPS实验的输入列选取顺序。
中点采样器复用 `../anchor_midpoint_fps_20261110/core.py`，每轮回退 floor(d/2) 跳。

```bash
.venv/bin/python -B reproduction/anchor_midpoint_fps_20261110/test_protocol.py
.venv/bin/python -B -u reproduction/anchor_midpoint_downstream_20261110/run.py \
  --output task/downstream_task/outputs/anchor_midpoint_downstream_20261110 --gpus 0 1
```

同源码同配置续跑加 `--resume`；仅汇总加 `--report-only`。
最终要求 completion.json 中 completed=expected=36、failure_count=0、audit_passed=true。
保存全部距离、锚点路径、权重、表示与预测、训练历史、图/划分及源文件快照。
REPORT.md 保存Accuracy、Macro-F1和覆盖表；summary.csv、per_seed.csv和paired_deltas.csv
保留全部数值；historical_baseline_check.csv 显式核验重跑基线与旧表的指标差异。

固定标签划分、三seed；没有统计显著性结论。
选点列序仍参与训练，因此不能将分类差异单独归因于覆盖改变。

完成结论见 [RESULTS.md](RESULTS.md)：36/36、0失败、审计通过，旧表基线指标全部复现。
中点FPS改善四图平均最近距离，但tuned Accuracy四图均低于普通FPS，平均低1.20个百分点。
