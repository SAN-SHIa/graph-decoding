# Midpoint FPS, 2026-11-10

User-defined graph-only sampler: select the farthest unselected node from the
current anchor set; walk back to the midpoint of a shortest path to its nearest
anchor; add that midpoint; recompute distances before the next selection.

- Undirected, unweighted graph as in the prior FPS study. Original directed
  message-passing edges are unchanged. No coordinates/labels enter selection.
- First anchor: first node in RandomState(seed)'s full permutation. Farthest
  ties and downhill-path ties follow the same permutation. At each path step,
  choose a neighbour whose distance to the existing anchor set is one smaller.
  This defines a shortest path to a nearest existing anchor.
- Retreat floor(d/2) hops. For odd d choose the midpoint nearer the candidate;
  for d=1 retreat zero, ensuring no duplicate anchor. Recompute distances from
  the actual inserted midpoint (never the discarded candidate).
- Three policies: random, fps, midpoint. Coverage at budgets 8/16/32/64/500,
  evaluated on identical graph/seed pairs. Report max, mean, p95 nearest hops,
  fraction within 1 hop, and fraction of non-initial selections moved.
- Recovery: all ten valid datasets, E-ball/KNN, seeds 0/1/2, 500 anchors,
  100 epochs, Adam .002, unchanged BCSkip / loss / final-epoch dropout-off eval.
  Use the previous FPS experiment's cached graphs, fields, targets and 60/10/30
  train/val/test split. This is NOT the main structural5 batch's 70% supervision.
- Canonical column order: selected anchors sorted by the shared seeded full
  permutation. Same sets produce identical inputs, removing pure selection-order
  differences. These newly trained baselines supersede direct comparisons to
  old FPS numbers for this experiment. log1p + column zscore retains legacy
  Fortran normalization order. Same-seed/model-size initialization across policies.
- Save anchors, hops, full selection traces, position inputs, checkpoints,
  histories, predictions, source snapshot, input provenance and artifact hashes.
  Check compiled sampler against independent SciPy shortest paths on small
  graphs, exact legacy FPS, independent multi-source coverage, and full raw hops
  against independent GPU BFS. Replay every trained checkpoint and NumPy dG.
- Do not pick variants/budgets using test dG. Coverage does not imply recovery
  improvement; three seeds do not establish statistical significance.
