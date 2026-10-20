# Downstream anchor budget comparison — 2026-10-15

## Current user scope — square-root and power-law only, 2026-10-19

- The user superseded the proposed fixed-count expansion. Stop the old batch and retain its files as superseded; no fixed-count rules are part of the new experiment.
- Both downstream classification and geometry recovery run all thirteen rules: ceil(c*sqrt(N)) for c=1,5,10,15,20,25,30, and ceil(N^a) for a=3/5,2/3,3/4,4/5,5/6,9/10. Integer arithmetic determines all rounding exactly, with cap N.
- All thirteen rules are trained fresh with seeds 0/1/2: downstream 4*3*13=156 fits, geometry 20 valid graph conditions*3*13=780 fits. Geometry retains all eleven requested datasets and records disconnected clusters as unsupported rather than modifying its graphs.
- The coefficient-one square-root rule now rounds up consistently with all other square-root rules, so it is explicitly sqrt1 rather than the old floor-rounded sqrt setting.
- Preserve numerical training, random singleton sampling, label splits and held-out-coordinate protocol. No fixed-count baseline is required. Historical sqrt20 results provide a replay control where available, without visual highlighting.
- Use GPU 1 for downstream and GPU 3 for geometry initially; both tasks have dedicated outputs and resume support. Never interfere with unrelated processes.
- Final Pareto figures compare only these square-root/power-law rules with equal visual treatment. Geometry uses the within-condition geometric mean of all thirteen rules as its reference. Test values are reported separately and never enter rule nomination.

## Superseded proposal: supplemental rule expansion — 2026-10-19

- Preserve uniform singleton-anchor sampling, graph/split identities, optimizer, 400 epochs and seeds 0/1/2.
- Add nine predeclared rules: fixed 256/1500/2000/3000, ceil(10*sqrt(N)), ceil(15*sqrt(N)), ceil(25*sqrt(N)), ceil(30*sqrt(N)), and ceil(N^(2/3)). All counts are exact integer formulas, capped at N and at least one.
- Train these nine additions plus two historical control settings (500 and sqrt20) anew: 11*4*3=132 fits. The controls check replay consistency; neither is privileged in the combined Pareto presentation.
- Re-audit the previous eight-rule batch, retaining old data for the six rules not present as fresh additions/control, and replacing overlapping rules with fresh control results in the final 17-rule view. Keep explicit result and embedding provenance.
- With the user's subsequent request to expand both tasks, use currently free GPU 1 for downstream (three workers) and GPU 3 for the independent geometry expansion. Never interfere with existing processes. Record device assignment in the experiment configuration and each fresh downstream result.
- Rank/read out all rules uniformly. Show validation-only Pareto membership for both average anchor cost and summed N*m positional-array cost. No fixed-500 visual reference, color highlight or recommendation.
- The previous report/CSV format still writes historical paired diagnostics for provenance, but the combined report and figures show all seventeen rules without a nominated baseline.
- Candidate expansion is exploratory after inspecting previous experiments; validation scores are reused for development. Three seeds and one fixed label split cannot support significance or a universal scaling-law claim.
- On completion replay every fresh saved probe/prediction, audit frozen-source numerical functions and graph/split/anchor identity, compare fresh controls with historical embeddings/predictions, and export all numerical data plus revised Pareto figures.

User request: compare GeoAnD with floor(N/10) singleton landmarks against fixed 500, and compare both with existing other methods.

## Expanded rerun requested after the two-rule comparison

- Supported rules: fixed 500, fixed 1000, floor(sqrt(N)), floor(log2(N)) squared, floor(N/20), floor(N/10), floor(N/5), ceil(20*sqrt(N)). Every rule is capped at N and at least 1. `sqrt20` is an exploratory scaling rule, not a previously established default.
- Expanded run passes all eight rules explicitly. CLI defaults remain 500/n10 for the original comparison. All 8 x 4 datasets x 3 seeds = 96 GeoAnD fits are trained anew, including 500 and n10. Do not substitute previous GeoAnD outputs for these runs.
- Preserve exact sampling, graph, split, training and probe logic below. Candidate counts are computed without labels. Smaller same-seed anchor sets remain nested prefixes.
- Read out both validation Accuracy and validation Macro-F1; nominate a rule separately for each using equal dataset weights. Also nominate the smallest mean actual anchor budget within 0.5 pp of the best mean validation Accuracy. This tolerance is practical, not statistical. No test values enter these nominations. Probe C continues to be selected by validation Accuracy under the unchanged protocol.
- Save paired per-seed differences against fresh 500 for every rule, both probe protocols, and actual counts/parameter counts/preprocessing/training durations. Historical non-GeoAnD baselines are re-audited and reused.
- The old two-rule batch and source snapshot remain untouched. New source hashes and dedicated outputs identify this rerun.

## Original two-rule protocol, retained for provenance

- Datasets: Cora, CiteSeer, PubMed, Photo. N is the actual node count of the prepared largest connected component, not the raw dataset size. Ratios give 248, 212, 1971, 748 anchors respectively. All counts are positive and capped at N.
- Seeds: 0, 1, 2. Both GeoAnD settings are trained anew: 24 fits, no historic GeoAnD scores substituted for retraining.
- Unchanged uniform random sampling without replacement, RandomState(seed). Same-seed smaller anchor sets are prefixes of the larger sets; record and check all anchor IDs. Fixed throughout training. No label or coordinate enters anchor preprocessing.
- Use the existing landmark_positions and edge_bce_tuning.core.fit unchanged. Existing SkipLandmarkEncoder: 8-D output, 32-D position projection, 400 epochs, Adam lr=0.004, zero weight decay, clipping=1, edge BCE only, positive pairs <=50000 per epoch, equal negative count. No hyperparameter or checkpoint selection.
- Use existing split_seed=0 and the exact graph, labels and masks of the reference batch. Original attributes excluded. Training is transductive: the visible graph includes all nodes.
- Main readout: existing tuned linear probe (training-only standardization, C chosen on validation only); also report author C=1 raw probe. Report validation and test accuracy and test Macro-F1, mean and sample SD across three seeds. Show paired n10-minus-500 deltas for every seed. Do not infer significance from three seeds.
- Baselines: reuse the ten non-GeoAnD methods from pgnn_bce400_20260920: ICML2023, GCN/GAT/GIN/SAGE/PNA, SimpleScale, Scale-GNN, native P-GNN and 8-D P-GNN. Verify graph and complete split identity, replay both linear probes and predictions, record source hashes. These are audited historical baselines, not newly trained runs. The two old GeoAnD results are not a baseline method; audit old 500 outputs as a replay diagnostic only.
- Old source hashes predate repository reorganization. Verify AST equivalence of the original numerical functions/classes for sampling, encoder, edge loss/sampler, optimizer loop and probes against the frozen edge-BCE source. Record the current shared-source hash as a new identity rather than claiming byte-identical paths.
- Current m affects projection parameters and initialization RNG consumption. Methods have different inputs and costs; native P-GNN has a different output dimension. This is not a same-input, same-parameter or equal-compute comparison. Edge training budgets are shared; ICML is an untrained numerical reconstruction.
- New dedicated output, source snapshot and provenance. Save fresh embeddings, predictions, checkpoints, histories, anchor metadata, graph/split identities, runtime and GPU peak memory. At completion independently replay saved probes and verify weights/shape/history, then produce tables and CSVs. Leave all historical output untouched.
