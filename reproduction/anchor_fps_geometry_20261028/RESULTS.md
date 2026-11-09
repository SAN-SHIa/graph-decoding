# GeoAnD流形恢复：随机锚点 vs FPS 完成结果

有效训练120/120完成，另12项clusters断连条件明确不支持；最终失败0，审计通过。全部训练来自本次请求，118项在数值修正前完成且与修正后输入逐元素一致，保留来源记录后仅补训缺失2项。
同500锚点、同2维输出、100轮Adam=.002、同图/结构字段/约60%训练10%验证30%测试划分，训练节点坐标监督dG；这不是下游BCE+8维逻辑回归设置。每条件3seed，模型79,268参数，配对初始化哈希一致。

## 结论

FPS在20个条件中有11个测试dG均值更低，9个更高。各条件均值的FPS/Random误差比取等权几何平均为0.97546，对应整体相对降低2.45%；验证dG相对降低3.12%。
只用训练节点拟合旋转后评价测试坐标，几何平均误差比为0.97530，结论相近。60个逐seed配对中FPS测试dG更低33次。
FPS的总体收益有限且依赖流形与构图，不能视为普遍更优；固定3seed不构成显著性证明，不自动更换默认随机采样。

## FPS相对Random的测试dG变化（%）

负值表示误差降低、FPS更好。每格先对3seed取均值，再计算相对变化；不是百分点。

| 数据集 | E-ball | KNN |
|---|---:|---:|
| moon | -3.01% | +3.88% |
| circles | -5.95% | +1.55% |
| spiral | +8.42% | +20.01% |
| swissroll2d | +4.86% | -10.81% |
| scurve2d | -3.46% | -0.86% |
| grid | +5.79% | -0.73% |
| ring | -9.80% | -22.94% |
| line | -11.51% | -2.31% |
| wave | -31.29% | +4.05% |
| adult | +4.26% | +15.38% |

wave/E-ball与ring/KNN改善较多；spiral/KNN与adult/KNN退化较多。FPS优化的是图覆盖代理，不直接最小化几何恢复误差。

## 审计及数值修正

120份权重逐项前向重放；原图/目标/结构字段/划分及文件哈希核验；全部原始跳数通过独立CUDA多源BFS重算；FPS贪心顺序与随机锚点身份核验；独立NumPy SVD重算dG通过。随机位置在训练前与当前legacy函数逐元素核验。
初轮在swissroll2d seed0 KNN的随机输入发现约1e-9标准化差异，来源是C/Fortran内存布局的浮点归约顺序。v2显式采用legacy的Fortran布局。118份已有输入均与v2逐元素相同，按SHA256/来源清单保留，补训其余2项；旧失败批次与日志完整保留，未混作成功结果。
代码、数据预处理与评估已做4项数学/最短路实现检查及完整moon冒烟。所有新代码独立放置，原有共享模型/训练/评估函数和默认随机锚点不修改。
最终目录：task/geoand/outputs/anchor_fps_geometry_v2_20261028；completion.json、audit.json、retained_results.json为完成和来源证据。summary.csv/per_seed.csv/paired_deltas.csv保存完整数值。

## 完整均值与标准差及两种评价定义


# GeoAnD流形恢复：Random vs FPS

已保存120次训练；明确不支持12项；名义总数132。完成须completion.json审计通过。
固定500锚点、2维坐标输出、100轮Adam=.002；只用训练节点坐标的dG损失；约60/10/30 train/val/test。同图、划分、结构字段、初始化，只改变选点。
dG为正交旋转/反射对齐后的平均平方距离，无中心化或尺度拟合；各split独立对齐，越小越好。下面表以×10⁻³显示。

## 验证dG（×10⁻³）

| 数据集 | 图 | n | Random | FPS | FPS/Random均值比 |
|---|---|---:|---:|---:|---:|
| moon | EBALL | 3/3 | 1.53 ± 0.261 | 1.487 ± 0.149 | 0.972 |
| moon | KNN | 3/3 | 2.184 ± 0.159 | 2.295 ± 0.0148 | 1.050 |
| circles | EBALL | 3/3 | 0.641 ± 0.0679 | 0.6108 ± 0.0792 | 0.953 |
| circles | KNN | 3/3 | 0.8181 ± 0.101 | 0.8335 ± 0.207 | 1.019 |
| spiral | EBALL | 3/3 | 171.8 ± 51.8 | 186 ± 30.5 | 1.083 |
| spiral | KNN | 3/3 | 212.6 ± 35.8 | 265.9 ± 76.1 | 1.251 |
| swissroll2d | EBALL | 3/3 | 134.8 ± 24.8 | 149.9 ± 26.4 | 1.112 |
| swissroll2d | KNN | 3/3 | 204.7 ± 18.4 | 181.3 ± 29.8 | 0.885 |
| scurve2d | EBALL | 3/3 | 8.146 ± 0.381 | 7.81 ± 0.638 | 0.959 |
| scurve2d | KNN | 3/3 | 8.29 ± 0.801 | 8.124 ± 0.613 | 0.980 |
| grid | EBALL | 3/3 | 0.2951 ± 0.0591 | 0.3266 ± 0.087 | 1.107 |
| grid | KNN | 3/3 | 0.4603 ± 0.0776 | 0.4308 ± 0.115 | 0.936 |
| ring | EBALL | 3/3 | 0.9584 ± 0.277 | 0.8573 ± 0.0967 | 0.894 |
| ring | KNN | 3/3 | 1.355 ± 0.121 | 1.08 ± 0.215 | 0.797 |
| line | EBALL | 3/3 | 2.96 ± 1.23 | 2.618 ± 0.456 | 0.884 |
| line | KNN | 3/3 | 0.8611 ± 0.151 | 0.8033 ± 0.277 | 0.933 |
| wave | EBALL | 3/3 | 27.96 ± 2.18 | 19.21 ± 2.67 | 0.687 |
| wave | KNN | 3/3 | 19.8 ± 3.27 | 20.02 ± 4.4 | 1.011 |
| adult | EBALL | 3/3 | 3.512 ± 0.329 | 2.94 ± 0.235 | 0.837 |
| adult | KNN | 3/3 | 6.663 ± 2.78 | 8.042 ± 5.5 | 1.207 |

## 测试dG（×10⁻³）

| 数据集 | 图 | n | Random | FPS | FPS/Random均值比 |
|---|---|---:|---:|---:|---:|
| moon | EBALL | 3/3 | 1.508 ± 0.246 | 1.463 ± 0.2 | 0.970 |
| moon | KNN | 3/3 | 2.117 ± 0.101 | 2.199 ± 0.0755 | 1.039 |
| circles | EBALL | 3/3 | 0.6408 ± 0.0159 | 0.6027 ± 0.0485 | 0.941 |
| circles | KNN | 3/3 | 0.8073 ± 0.0512 | 0.8198 ± 0.152 | 1.016 |
| spiral | EBALL | 3/3 | 183.6 ± 66.5 | 199.1 ± 38.2 | 1.084 |
| spiral | KNN | 3/3 | 260.2 ± 73 | 312.3 ± 110 | 1.200 |
| swissroll2d | EBALL | 3/3 | 140.8 ± 16 | 147.6 ± 19.8 | 1.049 |
| swissroll2d | KNN | 3/3 | 215.8 ± 21 | 192.5 ± 25.4 | 0.892 |
| scurve2d | EBALL | 3/3 | 7.587 ± 0.817 | 7.324 ± 0.505 | 0.965 |
| scurve2d | KNN | 3/3 | 8.25 ± 0.41 | 8.179 ± 0.225 | 0.991 |
| grid | EBALL | 3/3 | 0.2724 ± 0.0309 | 0.2881 ± 0.0498 | 1.058 |
| grid | KNN | 3/3 | 0.4333 ± 0.0696 | 0.4301 ± 0.0907 | 0.993 |
| ring | EBALL | 3/3 | 1.028 ± 0.313 | 0.927 ± 0.149 | 0.902 |
| ring | KNN | 3/3 | 1.441 ± 0.159 | 1.111 ± 0.274 | 0.771 |
| line | EBALL | 3/3 | 2.99 ± 1.26 | 2.646 ± 0.591 | 0.885 |
| line | KNN | 3/3 | 0.9203 ± 0.263 | 0.899 ± 0.368 | 0.977 |
| wave | EBALL | 3/3 | 28.84 ± 1.92 | 19.82 ± 1.81 | 0.687 |
| wave | KNN | 3/3 | 20.24 ± 3.49 | 21.06 ± 5.37 | 1.041 |
| adult | EBALL | 3/3 | 2.649 ± 0.197 | 2.762 ± 0.33 | 1.043 |
| adult | KNN | 3/3 | 5.321 ± 0.748 | 6.14 ± 2.34 | 1.154 |

## 训练节点拟合旋转后的测试误差（×10⁻³）

| 数据集 | 图 | n | Random | FPS | FPS/Random均值比 |
|---|---|---:|---:|---:|---:|
| moon | EBALL | 3/3 | 1.509 ± 0.247 | 1.463 ± 0.2 | 0.970 |
| moon | KNN | 3/3 | 2.118 ± 0.1 | 2.199 ± 0.0759 | 1.039 |
| circles | EBALL | 3/3 | 0.6409 ± 0.0158 | 0.6029 ± 0.0487 | 0.941 |
| circles | KNN | 3/3 | 0.8074 ± 0.0512 | 0.8198 ± 0.152 | 1.015 |
| spiral | EBALL | 3/3 | 183.6 ± 66.5 | 199.1 ± 38.2 | 1.084 |
| spiral | KNN | 3/3 | 260.3 ± 73.1 | 312.3 ± 110 | 1.200 |
| swissroll2d | EBALL | 3/3 | 140.8 ± 16.1 | 147.7 ± 19.8 | 1.049 |
| swissroll2d | KNN | 3/3 | 215.9 ± 20.9 | 192.5 ± 25.3 | 0.891 |
| scurve2d | EBALL | 3/3 | 7.589 ± 0.817 | 7.327 ± 0.508 | 0.965 |
| scurve2d | KNN | 3/3 | 8.25 ± 0.41 | 8.179 ± 0.225 | 0.991 |
| grid | EBALL | 3/3 | 0.2726 ± 0.0311 | 0.2883 ± 0.0497 | 1.058 |
| grid | KNN | 3/3 | 0.4336 ± 0.07 | 0.4302 ± 0.0907 | 0.992 |
| ring | EBALL | 3/3 | 1.028 ± 0.314 | 0.9274 ± 0.15 | 0.902 |
| ring | KNN | 3/3 | 1.441 ± 0.159 | 1.111 ± 0.274 | 0.771 |
| line | EBALL | 3/3 | 2.993 ± 1.26 | 2.648 ± 0.591 | 0.885 |
| line | KNN | 3/3 | 0.9207 ± 0.263 | 0.8998 ± 0.37 | 0.977 |
| wave | EBALL | 3/3 | 28.84 ± 1.92 | 19.83 ± 1.82 | 0.687 |
| wave | KNN | 3/3 | 20.26 ± 3.48 | 21.08 ± 5.36 | 1.041 |
| adult | EBALL | 3/3 | 2.656 ± 0.187 | 2.767 ± 0.333 | 1.042 |
| adult | KNN | 3/3 | 5.337 ± 0.771 | 6.147 ± 2.35 | 1.152 |

## 汇总（仅完整配对条件）

{
  "val_dG": {
    "conditions": 20,
    "fps_better": 12,
    "geomean_ratio": 0.9688448552327804,
    "median_ratio": 0.9654475725566405
  },
  "test_dG": {
    "conditions": 20,
    "fps_better": 11,
    "geomean_ratio": 0.9754577325338154,
    "median_ratio": 0.9920356081630567
  },
  "test_train_rotation_error": {
    "conditions": 20,
    "fps_better": 11,
    "geomean_ratio": 0.9752997122146372,
    "median_ratio": 0.9917392087521073
  }
}

固定配置比较，不按测试结果挑选策略；seed同时改变部分图实例/划分/锚点和初始化，组间逐seed共享这些因素。三seed不构成显著性证明。
训练节点拟合旋转的测试误差不会用测试坐标拟合对齐，与历史独立split对齐的dG分别列出。覆盖不是几何误差的充分代理。

不支持（不得填零或计作失败）：[{"experiment_id": "e5f3be31a8721943c6592dcbca4a1536e42295560f8637577e63caef194de33f", "dataset": "clusters", "seed": 0, "graph": "EBALL", "components": 2, "policies": ["random", "fps"], "reason": "disconnected_graph", "graph_sha256": "0d436ab969b96bb4e1cec73e4a78a39d448ba5e70ef5fb47d27437fc8303b069"}, {"experiment_id": "e5f3be31a8721943c6592dcbca4a1536e42295560f8637577e63caef194de33f", "dataset": "clusters", "seed": 0, "graph": "KNN", "components": 2, "policies": ["random", "fps"], "reason": "disconnected_graph", "graph_sha256": "7aec99f718dbedbb43774604d40ef4429094f6f4cdbaa3c17a345af2c8b03107"}, {"experiment_id": "e5f3be31a8721943c6592dcbca4a1536e42295560f8637577e63caef194de33f", "dataset": "clusters", "seed": 1, "graph": "EBALL", "components": 2, "policies": ["random", "fps"], "reason": "disconnected_graph", "graph_sha256": "0d436ab969b96bb4e1cec73e4a78a39d448ba5e70ef5fb47d27437fc8303b069"}, {"experiment_id": "e5f3be31a8721943c6592dcbca4a1536e42295560f8637577e63caef194de33f", "dataset": "clusters", "seed": 1, "graph": "KNN", "components": 2, "policies": ["random", "fps"], "reason": "disconnected_graph", "graph_sha256": "7aec99f718dbedbb43774604d40ef4429094f6f4cdbaa3c17a345af2c8b03107"}, {"experiment_id": "e5f3be31a8721943c6592dcbca4a1536e42295560f8637577e63caef194de33f", "dataset": "clusters", "seed": 2, "graph": "EBALL", "components": 2, "policies": ["random", "fps"], "reason": "disconnected_graph", "graph_sha256": "0d436ab969b96bb4e1cec73e4a78a39d448ba5e70ef5fb47d27437fc8303b069"}, {"experiment_id": "e5f3be31a8721943c6592dcbca4a1536e42295560f8637577e63caef194de33f", "dataset": "clusters", "seed": 2, "graph": "KNN", "components": 2, "policies": ["random", "fps"], "reason": "disconnected_graph", "graph_sha256": "7aec99f718dbedbb43774604d40ef4429094f6f4cdbaa3c17a345af2c8b03107"}]
