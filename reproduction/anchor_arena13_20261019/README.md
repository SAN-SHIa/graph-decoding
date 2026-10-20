# Arena-style views of the 13 current anchor rules

Uses the installed `arena-chart` skill's canonical `draw_chart` and `auto_frontier`.
One geometry aggregate and four separate downstream datasets; no new training.

```bash
/home/lirq/yanglei/.codex/skill-runtimes/arena-chart/bin/python /home/lirq/yanglei/geo-and/reproduction/anchor_arena13_20261019/render.py
```

Current outputs: `/home/lirq/yanglei/geo-and/task/geoand/outputs/anchor_arena13_helvetica_20261019/`.
Each figure has PNG/SVG/PDF, the underlying rich CSV, and a skill-compatible
style JSON. The combined PDF has five pages. The four-chart PNG is a preview
of the standalone downstream figures and does not pool the measurements.

The source batches are `anchor_power13_geometry_20261019` (780 fits) and
`anchor_power13_downstream_20261019` (156 fits). The renderer checks saved
result identities, anchor formulas/indices, graph/split identity and validation
means/SD before rendering. It retains original geometric normalization and
uses the original tuned probe's validation Accuracy for each downstream plot.

Budget increases left to right on a logarithmic axis. Geometry shows smaller
positive normalized dG higher on the page through an internal negative-score
adapter. Costs are actual anchors, not measured runtime. Labels alone move;
no data coordinates are jittered. Pareto lines are computed on validation
means, and downstream whiskers show sample SD across three seeds.

The current revision uses the locally installed Helvetica Neue Regular file
for plain text, pure black Regular titles, and Computer Modern mathematics.
There is no figure footer. Label leaders have at least 44 pt visible length;
placement avoids overlapping boxes, leader crossings and covering the frontier.

All thirteen formulas round up and cap at N. Geometry averages twenty
conditions: eight 5000-node datasets, 4900-node grid and 2490-node Adult,
each under EBALL/KNN. Disconnected clusters is excluded as unsupported.
Full provenance and QA records are in the output folder. A rerun resets
`visual_inspection` to `pending` until the actual exported files are inspected.
