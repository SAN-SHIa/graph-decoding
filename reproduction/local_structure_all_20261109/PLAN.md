# All structural descriptors: frozen validation protocol

Requested 2026-11-09: concatenate every previously evaluated descriptor.
Order: E, D, C, H-index, Coreness, PageRank, Betweenness64, Closeness64,
CI(radius=1), CI(radius=2), Stationary, TriangleCount, CycleRatio.
These are 12 metric families / 13 channels; retain redundant or constant columns.
Historical E preserves its graph-specific spectral/stationary semantics.

Three fresh groups: EDC (original 3 channels), EDC_zero13 (EDC followed by ten
zero columns), ALL13 (all thirteen standardized columns). ALL13 and EDC_zero13
have identical model dimensions/initial states; EDC retains the old architecture.
The zero-padded control has equal nominal parameters but inactive extra inputs,
so it is not an equal-effective-capacity model. Report parameters explicitly.

All features enter BOTH the first GraphSAGE layer and the two scaling gates.
First-layer input expands from 37 to 47, gates from 3 to 13. Shared weights are
copied from the original seeded initialization, preserving feature-column mapping
and dropout RNG. Additional first-layer weights use N(0, .001), additional gate
weights use U(-1/sqrt(13), 1/sqrt(13)). No new hyperparameter search.
Position projection, position skip, later layers, widths and dropout stay fixed.

Use verified round1/round2 feature caches with original raw-Z-score convention,
no new transformations. H/core and other candidate metrics were computed on the
simple unweighted undirected union; E/D/C keep their historical cached values.
PageRank alpha=.85; BC/Closeness use the same 64 fixed sources, seed20261020.
Cycle Ratio retains the audited exact definition. Verify hashes, columns,
anchors, positions, graphs, splits and finite values before every group.

Six conditions: moon and swissroll2d × EBALL/KNN; Cora and PubMed fixed split0.
Seeds0–4, 500 uniform-without-replacement original anchors. 3×6×5=90 fresh fits.
Geometry uses existing coordinates and 60/10/30 split, 2D output, Adam .002,
100 epochs of train dG. Downstream uses original edge BCE fit, Adam .004,
400 epochs, balanced edges/nonedges, 8D output and frozen linear probes.
No class labels or original node attributes enter the downstream encoder.
Historical geometry scatter semantics; deterministic downstream operations.
Final epochs only; validation selects LR C; no test-based feature selection.

Preserve model/embedding/prediction/history artifacts; replay every checkpoint,
independently recompute validation metrics, rerun probes, then atomically commit
result metadata. Same seed/condition shares initialization of common weights,
graph, split, anchor IDs and positions. Freeze source and input manifests.
Smoke covers all six conditions, seed0, two epochs, 18 fits; never pool it.
One worker on GPU2 initially, selected after inspecting current memory usage.

Report per-condition 5-seed mean/sample SD and paired changes against BOTH
controls. Per seed aggregate geometry with the four-condition geometric mean;
downstream with the equal-weight Cora/PubMed arithmetic mean, then summarize
across seeds. Save paired confidence intervals as exploratory, uncorrected.
Do not replace defaults or infer universal benefit from these representative
conditions. This is a new experiment; no historical trained models are reused.
