# P-GNN completion: fixed learning rate .004, 400 epochs, pure edge BCE

- Four LCC graphs, fixed split_seed=0, seeds 0/1/2, no original node attributes or class labels for encoder training.
- Two variants: pgnn_native_edge and pgnn_8d_edge. 24 new runs plus 108 verified references from baselines_bce400_20260918 = 132 entries.
- Native architecture directly uses vendored official P-GNN commit 74a7d3ed4af435d74dccc7bb8751d3f1789c5bce, two layers, hidden32, dropout .5, five graph-derived input fields (log1p base counts). Native output is row-L2-normalized, K=floor(log2(N)) squared: 121/121/196/144.
- 8D adaptation adds Linear(K,8) and row L2 normalization, explicitly not the unmodified native architecture.
- Official multiscale anchor sets c=1, fixed per run (permute_no semantics), exact unweighted graph hop distances and nearest-set representative. Not 500 singleton landmarks, not geometric distances. Same anchor mechanism as previous pgnn_comparison, not official default epoch-wise resampling.
- Adam lr=.004 weight_decay=0, clipnorm1, 400 epochs, Q=min(50000,undirected edges), Q true-edge positives and Q nonedge negatives, dot-product BCE positive/negative means equally weighted. No walk head/loss, dG, or auxiliary losses.
- Same training/splits/budget as existing comparison, not identical architecture/dropout/features/parameters or individually tuned optimal hyperparameters.
- Frozen embedding probes: train-only standardization + validation-selected C, and raw C1; report test Accuracy and Macro-F1 mean/sample SD for all methods. Model row normalization is separate from probe standardization.
- All existing reference graphs, splits, predictions, probe scores, and trained-model checkpoint provenance verified. Do not edit previous results. Final audit recomputes probes and checks BCE-only histories, dimensions, completeness and source hashes.
- Dedicated smoke output uses two epochs, not formal results. This is P-GNN adapted to current transductive node classification protocol, not a complete reproduction of the original paper tasks.
