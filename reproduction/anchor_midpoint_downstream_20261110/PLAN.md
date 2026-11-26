# Downstream midpoint FPS, 2026-11-10

Extend the user's Random/FPS Accuracy table with graph-shortest-path midpoint FPS.
Four datasets Cora/CiteSeer/PubMed/Photo, seeds 0/1/2, 500 anchors, 36 fresh fits.

Preserve the original downstream FPS protocol: largest component, topology-only
encoder, fixed split_seed=0, 8D SkipLandmarkEncoder, pure edge BCE, 400 final-epoch
updates, Adam .004, wd=0, clip=1, max50000 positives, equal negatives,
edge-sampling seed=seed+7103. Existing shared trainer/probes remain unchanged.
The user's table uses tuned probes: scaler fitted on training nodes, C selected
by validation Accuracy among .01/.1/1/10/100; tie chooses smaller C.
Report author probes separately, as well as Macro-F1 and paired differences.

Random and FPS use the original implementation and selection-order input columns
verbatim. Midpoint uses the first anchor and all ties from the same seeded full
permutation; retreat floor(d/2) downhill shortest-path steps, choosing the midpoint
nearer the farthest candidate for odd distances. For d=1 stay at the candidate.
Update distances from the actual new anchor. No labels/coordinates enter selection.
Midpoint columns retain selection order, matching the original table's protocol.
This experiment measures selection plus order effects; unlike the geometry
midpoint study, it does not isolate set changes with canonical column sorting.

Use identical-seed initial weights and edge-sampling streams. Save original
reference identities, graph/fields/splits, all hops, positions, selection traces,
checkpoints, embeddings, predictions, full training histories, hashes and source.
Independently recompute all distances with SciPy; replay midpoint greedy/path
choices, coverage and old FPS order; replay every checkpoint and both probes.
Baseline input identities and resulting metrics must be compared with the user's
original saved batch; report discrepancies instead of silently substituting rows.
All 36 fits must be audited. 2-epoch smoke is excluded. Fixed-split 3seed does not
establish statistical significance. No tuning strategies on test results.
