# GeoAnD square-root and power-law budget expansion

Current user scope: keep uniform random singleton-anchor selection, remove fixed budgets from the new comparison, extend both geometry and downstream classification, and use three seeds per rule. Rules round up exactly using integer arithmetic and are capped at the node count.

- Square-root coefficients: 1, 5, 10, 15, 20, 25, 30.
- Power exponents: 3/5, 2/3, 3/4, 4/5, 5/6, 9/10.
- Downstream: 4 datasets × 13 rules × 3 seeds = 156 fresh fits, 400 epochs.
- Geometry: 20 valid dataset/graph conditions × 13 rules × 3 seeds = 780 fresh fits, 100 epochs. All 11 original datasets are requested; disconnected clusters is recorded as unsupported for both graph constructions.

The numerical training functions and graph/split protocol remain unchanged. The previous proposed fixed-count expansion was stopped and marked superseded; it is not included in this analysis.

Training scripts:

- `/home/lirq/yanglei/geo-and/task/downstream_task/anchor_ratio/run.py`
- `/home/lirq/yanglei/geo-and/task/geoand/experiments/anchor_sensitivity/extend_powers.py`
- Shared exact count formulas: `/home/lirq/yanglei/geo-and/task/downstream_task/anchor_ratio/budget_rules.py`

Geometry initially used GPU 3. Once downstream completed, the local one-off `resume_geometry.py` redistributed unfinished groups across GPU 1 and GPU 3 without changing the frozen scientific source, experiment identifier, completed results or seeds. That scheduler is not a required committed entry point. Use the original training driver's `--resume` interface for a matching batch. The runtime scheduling change is recorded separately in `runtime_resume.json`; each newly trained result records its actual device. Its original config retains the initial GPU setting, so inspect runtime metadata for the complete device history.

Render and audit after both batches complete:

```bash
/home/lirq/yanglei/geo-and/.venv/bin/python /home/lirq/yanglei/geo-and/reproduction/anchor_power13_20261019/evaluate_selected_geometry.py
/home/lirq/anaconda3/bin/python /home/lirq/yanglei/geo-and/reproduction/anchor_power13_20261019/render.py
```

The first command evaluates held-out geometry nodes only for the policies already selected by validation; it does not refit on validation nodes or use test values to choose rules.

Use `--downstream-only` to inspect the completed downstream batch while geometry is still running. This produces a clearly labeled `DOWNSTREAM_REPORT.md`, and no geometry comparison.

Combined outputs:

`/home/lirq/yanglei/geo-and/task/geoand/outputs/anchor_power13_comparison_20261019/`

All figures show all thirteen rules with equal labels. Frontier membership and the highest validation mean are the only visual distinctions. Test metrics are reported separately and never used for selecting frontiers or budget-tolerance choices. No fixed-count normalization or reference is used. Geometry normalizes each condition against the geometric mean across all thirteen rules.

Costs are mean actual anchors or summed float32 positional-array payload, not runtime or peak memory. Three seeds and one fixed downstream split do not establish statistical significance, a unique knee, or a universal scaling formula. The new candidates are exploratory additions after seeing earlier results.
