# High anchor budgets, up to every node

## Current five-page figure set (2026-10-20)

After retaining all completed experiment outputs described below, run from the
repository root:

```bash
/home/lirq/yanglei/.codex/skill-runtimes/arena-chart/bin/python reproduction/anchor_high_budget_20261019/render_raw_units.py --linear-x
```

The current deliverable is
`task/geoand/outputs/anchor_high_budget_linear_units_20261020/all_arena_figures.pdf`:
one geometry panel plus Cora, CiteSeer, PubMed and Photo on separate pages.
Geometry uses an increasing linear anchor-count axis starting at zero and raw
validation dG in ×10⁻³ units. Within each condition, average five seed errors;
then take the equal-weight geometric mean over twenty conditions. No reference
normalization enters this panel. All measured points remain unchanged; the green
line joins validation Pareto points without fitting or extending a saturation curve.
Downstream panels retain increasing log anchor axes and validation Accuracy
mean ± sample SD. Plain text is Helvetica Neue Regular; math is Computer Modern.

Omit `--linear-x` for the raw-error version with a log geometry axis. The older
`analyze.py` entry below retains the normalized reference view and also writes
resource summaries and paired boundary comparisons.

Rendering requires the locally installed `arena-chart` skill, its Python runtime
(NumPy, Matplotlib and Pillow), Helvetica Neue Regular, and `pdffonts`/`pdfinfo`.
Their local paths are defined in the shared renderer
`reproduction/anchor_arena13_20261019/render.py`; configure those paths on another
machine before rendering. Training uses the repository `.venv`.

Git excludes model weights, inputs, caches, logs and generated figures under
`outputs/`. Keep these artifacts separately: analysis audits saved source hashes,
checkpoints and predictions and cannot run from the source checkout alone.
The original thirteen-rule three-seed batches, five-seed extension and high-budget
extension form a dependency chain; the extension reuses prior results explicitly.
The earlier five-seed Arena outputs are also required to check previous coordinates.

Temporary GPU rebalancing and storage-recovery scripts from the original run are
local run records, rather than required entry points. `run.py --resume` provides
the committed resume interface for matching interrupted batches.

Adds eight rules to the completed thirteen-rule, five-seed experiment:
`sqrt40`, `sqrt50`, `sqrt60`, `sqrt70`, `power19_20`, `power49_50`,
`power99_100`, and `power1_1` (N).

At N=5000 these give 2829, 3536, 4243, 4950, 3267, 4217, 4592 and
5000 anchors. All rounding uses exact integer arithmetic. Capped duplicates
share a single fit with an explicit `alias.json`; each logical rule still
has five distinct seeds.

Expected new work: 760 distinct geometry fits (800 logical configurations),
130 distinct downstream fits (160 logical configurations). Combined with
the original results: 2100 geometry + 420 downstream logical results.

`run.py` calls the original numerical training functions and checks source
hashes; geometry reuses exact original graph/split inputs and full-budget
positions in RAM. Downstream computes its position features per unique
budget. No original models/results are overwritten.

Training outputs:

- `/home/lirq/yanglei/geo-and/task/geoand/outputs/anchor_high_budget_geometry_20261019`
- `/home/lirq/yanglei/geo-and/task/downstream_task/outputs/anchor_high_budget_downstream_20261019`

Inspect their `status.json`, `progress.json`, `launch.json` and `run.log`.
Initial scheduling uses six geometry workers on GPU 3 to overlap its CPU
shortest-path preprocessing, and three downstream workers on GPU 1.
Concurrency changes are scheduling changes, not changes to scientific identity.

`pipeline.py` waits for the owned batches, then runs `analyze.py` automatically.
Its status and log are in:

`/home/lirq/yanglei/geo-and/task/geoand/outputs/anchor_high_budget_comparison_20261019`

The analyzer independently verifies new checkpoints/predictions against
their saved audits, validates all old result hashes, resolves capped aliases,
and redraws 21 rules in the approved Arena style. Geometry retains the old
13-rule reference normalization, so the previous points keep their original
y values. Downstream charts combine identical budgets into a single point
with all equivalent rule labels, rather than jittering data coordinates.

Reproduce the analysis after both batches complete:

```bash
/home/lirq/yanglei/.codex/skill-runtimes/arena-chart/bin/python /home/lirq/yanglei/geo-and/reproduction/anchor_high_budget_20261019/analyze.py
```

Use `--downstream-only` and a separate `--out` to inspect the complete
downstream batch while geometry is still running. Smoke outputs are separate
and excluded. `test_rules.py` checks exact counts, preservation of all old rules,
prefix nesting through the full-node boundary, and capped-budget equivalence.
