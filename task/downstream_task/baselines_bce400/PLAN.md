# Existing encoders: fixed .004 / 400 epoch edge-BCE comparison

- Seven newly trained encoders: GCN, GAT, GIN, GraphSAGE, PNA, legacy Ours, Uniform3.
- Reuse and verify BC+position skip edge_lr004_e400 and ICML2023 from edge_bce_tuning_20260917.
- Four graphs Cora/CiteSeer/PubMed/Photo, largest connected component, fixed split_seed=0, seeds 0/1/2.
- 84 new training runs, 12 BC references, 12 ICML references: 108 results.
- Existing models.py and training.fit_encoder are unchanged. Output 8D, Adam .004, 400 epochs, weight_decay=0, gradient clip=1, maximum 50000 true positive edges per epoch, equal nonedge negatives, dot-product BCE only.
- Graph-derived five fields for baselines; legacy Ours routes two base and three structural fields separately. BC also uses 500 landmark hop-distance features with log transforms. This is NOT an identical-input architecture ablation or equal-parameter/FLOP comparison.
- No node attributes, geometry targets, walk reconstruction, or label supervision in encoders. Transductive node classification, not held-out link prediction.
- Frozen embeddings evaluated with both train-only standardization/validation-selected C and raw C=1 probes. Report mean/sample SD test Accuracy and Macro-F1 for all methods; no model/epoch selection.
- Fixed .004/400 was chosen previously for BC: not individually tuned optimal settings for every baseline.
- Reference graph, labels, masks, embeddings, predictions/probes and checkpoint provenance verified. Final audit recomputes probes, checks BCE history, source hashes and completeness.
- Dedicated output directory; do not edit historical outputs. Smoke runs use shorter epochs and are explicitly separate from formal results.
