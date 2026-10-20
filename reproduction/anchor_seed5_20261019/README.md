# Five-seed extension: all thirteen anchor budget rules

The user explicitly requested **all thirteen rules, five seeds per dataset**, superseding the initial suggestion to run two candidates with ten seeds. Both downstream classification and geometry recovery are included.

Seeds 0/1/2 are audited and reused from the completed `anchor_power13_*_20261019` batches. Only seeds 3/4 are newly trained:

| Task | Fresh fits | Reused fits | Combined fits |
|---|---:|---:|---:|
| Downstream, four datasets | 104 | 156 | 260 |
| Geometry, twenty valid graph conditions | 520 | 780 | 1300 |

The eleven original geometry datasets are requested. Disconnected clusters is recorded as unsupported for both graph constructions, as in the previous runs; no graph rewiring or node removal is introduced.

Downstream retains the fixed original label split and 400-epoch edge-BCE protocol. Geometry retains the original data/graph/split/anchor/initialization seed semantics and 100-epoch dG protocol. Training calls the original frozen numerical functions rather than reimplementing them.

## Running batches and audit status

- `/home/lirq/yanglei/geo-and/task/downstream_task/outputs/anchor_seed5_downstream_20261019/`
- `/home/lirq/yanglei/geo-and/task/geoand/outputs/anchor_seed5_geometry_20261019/`

Inspect each batch's `status.json`, `progress.json`, `launch.json`, and `run.log`. The original run used a local one-off `resume_geometry.py` to reassign geometry groups to two free GPUs; that scheduler is not a required committed entry point. Use the training driver's `--resume` interface for a matching interrupted batch. The historical scheduling change is recorded in `runtime_resume.json` and `resume_launch.json` without changing scientific identity or completed results. Only stop process groups created for this experiment; never touch unrelated jobs.

Original launch commands:

```bash
CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 /home/lirq/yanglei/geo-and/.venv/bin/python -u /home/lirq/yanglei/geo-and/reproduction/anchor_seed5_20261019/downstream.py --output /home/lirq/yanglei/geo-and/task/downstream_task/outputs/anchor_seed5_downstream_20261019 --devices cuda:1 --workers 3
CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 /home/lirq/yanglei/geo-and/.venv/bin/python -u /home/lirq/yanglei/geo-and/reproduction/anchor_seed5_20261019/geometry.py --output /home/lirq/yanglei/geo-and/task/geoand/outputs/anchor_seed5_geometry_20261019 --devices cuda:3 --workers 6
```

Use `--resume` for a matching interrupted batch. The four scientific driver files in `common.own_hashes()` and original numerical sources are frozen while workers run; do not edit them. Analysis and scheduling scripts are separate and have their own provenance.

## Disk handling

Root storage was nearly full. `compact_feature_caches.py` losslessly deflated only owned reconstructible `positions.pt` archives, freeing about 1.88 GiB. Every cache was loaded before/after compression and its tensor array compared exactly; tensor SHA256 values are unchanged. `cache_compaction.json` records both physical archive hashes and the common tensor hash. Models, predictions, histories and numerical results were not deleted.

New geometry preparation uses temporary `/dev/shm/yanglei_geo_seed5_*` caches. Exact edges, fields, coordinates and splits are persisted losslessly in `graph_inputs.npz`. Full checkpoints and predictions remain on disk. Large landmark matrices are reconstructed from the saved graph, seed, budget and frozen source instead of being saved repeatedly.

## Tests

`test_extension.py` checks exact five-seed merging, sample SD, duplicate/missing seed rejection, and runtime-independent identity. `test_statistics.py` checks paired five-seed t intervals and rejects treating graph conditions as extra independent seeds. Smoke runs verified the new downstream save/probe replay and geometry input roundtrip/prediction replay paths.

## Final analysis

After downstream completes:

```bash
/home/lirq/anaconda3/bin/python /home/lirq/yanglei/geo-and/reproduction/anchor_seed5_20261019/analyze.py --downstream-only
```

After both batches complete:

```bash
/home/lirq/yanglei/geo-and/.venv/bin/python /home/lirq/yanglei/geo-and/reproduction/anchor_seed5_20261019/evaluate_geometry_test.py
/home/lirq/anaconda3/bin/python /home/lirq/yanglei/geo-and/reproduction/anchor_seed5_20261019/analyze.py
```

The geometry test evaluator runs only after validation selection is saved. It scores the best-validation policy and the two prespecified focal candidates without selecting on test values or refitting on validation nodes.

Results are written to `/home/lirq/yanglei/geo-and/task/geoand/outputs/anchor_seed5_comparison_20261019/`. The five Pareto figures reuse the user's clean English style, increasing logarithmic anchor axes, stable thirteen-rule colors, a side legend, no footnotes and no narrative titles.

The focal exploratory paired comparison is `ceil(N^(2/3))` versus `ceil(20*sqrt(N))`. The CI uses five seed-level paired differences; the geometry macro comparison first averages condition-level log ratios within each seed. Five seeds are still few, and the intervals are conditional on this protocol and do not establish universal optimality or correct for post-selection/multiple comparisons. Old-three versus combined-five summaries overlap and are compared descriptively only.
