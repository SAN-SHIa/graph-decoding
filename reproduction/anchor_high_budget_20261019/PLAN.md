# High-budget extension to the all-node boundary

The user requested expanding the rules toward N after reviewing five-seed results.

- Preserve the old thirteen rules and their original five-seed results. Add sqrt coefficients 40/50/60/70 and powers 19/20, 49/50, 99/100, 1/1. Every count rounds up exactly and caps at N. The last rule is the full-node boundary.
- Both geometry and downstream classification retain seeds 0–4, original data/graph/split identities, uniform random singleton anchors, final-epoch evaluation, model/loss/optimizer and 100/400 epochs. No new label- or coordinate-based anchor selection.
- Smaller sets remain seeded random-permutation prefixes. For m=N all nodes are anchors, in seeded permutation order; initialization and column order remain seed dependent.
- Identical budgets on a given graph/seed produce identical inputs/model dimensions. Train each distinct added budget once and write explicit aliases for capped duplicates. Expected 760 new geometry fits and 130 new downstream fits, representing 800 and 160 logical configurations. No aliases count as independent observations.
- Geometry reuses original compact inputs/prepared caches. Compute full-budget distances once per graph/seed in RAM and slice columns; verify prefixes against independently computed small budgets. Do not persist N×N position matrices. Downstream continues independent per-budget landmark preprocessing, preserving its existing timing semantics.
- Use GPU 3 for geometry and GPU 1 for downstream, with three workers each, subject to fresh availability checks. Never touch unrelated processes. Record devices/concurrency; timings are descriptive and do not establish exclusive-GPU speedups.
- Save full model weights, predictions/embeddings, histories, anchors, measured timings and source hashes. Geometry records shared full-budget preprocessing separately. Downstream also records measured full per-fit elapsed time including probes/saving/audit, plus training and landmark preprocessing components.
- Reuse original graphs/splits rather than copying large caches. Estimated added fp32 model payload is about 678 MiB; reserve disk before each fit and stop cleanly if capacity becomes insufficient. Preserve all old artifacts.
- Smoke-check full budgets, alias handling, exact rounding, prefix equivalence and saved prediction/probe replay before formal runs. Resume only with matching scientific identity.
- On completion verify all new saved fits, old source hashes and aliases, combine 21 rules with five distinct seeds each, and recompute validation-only Pareto curves. Report aliases visibly in plots. Keep Helvetica Neue Regular, black Regular titles, Computer Modern math, increasing log budget axes and no footer. Test values never nominate a rule.
