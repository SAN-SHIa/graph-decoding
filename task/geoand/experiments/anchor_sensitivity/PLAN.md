# Geometry anchor-count sensitivity — 2026-10-15

User scope: all 11 geometry datasets, both existing graph constructions, three seeds, unchanged random sampling, include sqrt(N). Formal downstream classification experiments are excluded.

- Counts: 32, 64, 128, 256, 500, 1000, floor(sqrt(N)); cap at actual N.
- Seeds: 0, 1, 2. Requested N=5000. Grid actually has 4900 nodes, Adult 2490.
- Dataset K settings and E-ball settings match scripts/run_knn_eball.sh. Disconnected graphs are marked unsupported; no rewiring or node removal.
- Preserve original 30% test nodes. Split original training-node permutation into first floor(0.6*N) training nodes and remaining approximately 10% validation nodes. Same graph and split across all counts for a dataset/seed. Seeds can change graph generation, split, anchors and model initialization.
- Existing BCSkip, output dimension 2, projection width 32, 100 epochs, Adam lr=0.002, original dG loss/dropout. No added loss or clipping. Evaluate final weights with dropout off.
- Keep landmark_features unchanged: RandomState(seed).choice(N,min(N,m),replace=False). Uniform, without replacement, sampled once and fixed during training. No coordinates, labels, centrality or community information used in sampling.
- Reuse maximum-budget shortest-path features by prefix slicing only after testing exact equivalence to independently computed smaller budgets. Validate original RNG-selected indices for every fit. Save anchor IDs and column normalization metadata. Report shared preprocessing time per graph, not as separate-budget timing.
- Fit only on training-node coordinates. Compute train and validation dG separately from raw reconstruction, without whole-graph alignment. Transductive graph inputs include all graph nodes; their held-out coordinates are not training targets.
- Save inputs, graph/split hashes, positions, anchor indices, weights, raw predictions, loss histories, parameters, training duration and GPU peak allocated memory.
- Select by validation only: for each graph/dataset condition take mean dG across seeds, divide by same-batch 500 baseline, then geometric mean across conditions with equal weights. Prefer smallest mean actual anchor count within 5% of the best macro score. This tolerance is practical, not a significance test. Show full per-condition mean and sample standard deviation.
- Write selection.json before computing any test metrics. Report selected-policy test dG without refitting on validation nodes.
- Rerun 500 under this split; historic 70%-training scores are not directly comparable.
- Total requested: 11 datasets x 2 graphs x 7 policies x 3 seeds = 462 fits before unsupported conditions.
- Changing m changes projection parameters and initialization RNG consumption. This is pipeline sensitivity, not a parameter-matched causal effect. Shared-GPU timing is descriptive.
- Separate output directories, source snapshots and resume identity; historical sources and outputs remain unchanged. Smoke runs are excluded from conclusions.
