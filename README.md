# GeoAnD

[![arXiv](https://img.shields.io/badge/arXiv-2301.10956-b31b1b.svg)](https://arxiv.org/abs/2301.10956)

Extended implementation of [Graph Neural Networks can Recover the Hidden Features Solely from the Graph Structure](https://arxiv.org/abs/2301.10956) (ICML 2023) by Ryoma Sato. Formerly titled *GraphDecoding*.

**Method naming (canonical)** — internal keys / CLI values are unchanged (historical batches record them); display names are synchronized everywhere:

| Internal key | Model class | Display name |
|---|---|---|
| `legacy` | `GraphSAGE_SimpleScale` | SimpleScale |
| `uniform` | `GraphSAGE_UniformScale` | **Scale-GNN** |
| `bc_skip` | `BCSkip` | **GeoAnD (ours)** |
| `proposed` | `Net` | Proposed (ICML 2023) |
| `pgnn` / `gat` / `gin` / `position_mlp` | — | P-GNN / GAT / GIN / PositionMLP |
| downstream `ours_e400` / `ours_uniform3_e400` / `edge_lr004_e400` | ports of SimpleScale / Scale-GNN-3 / GeoAnD | ours(pre v1) / ours(pre v2) / GeoAnD(ours) |

> **2026-09-28 refactor**: the main-line code was restructured from `src/` into
> the `geoand/` package (behavior-preserving moves only). The two core
> experiments are reproducible via the [`reproduction/`](reproduction/README.md)
> layer: artifact audit (1,080 dG + 120 classification predictions), unit tests
> (64/64) and both smoke runs all pass after the refactor. Removed experiments
> (geometry_task, percolation, early drafts) are recoverable from git history.

---

## Method

**Core Problem**: Given a graph structure (nodes + edge connectivity), can we recover the hidden geometric features of nodes?

**SimpleScale Approach**:
1. **Input**: Random/trivial node features + structural descriptors (PageRank, degree, clustering coefficient, etc.)
2. **Architecture**: GraphSAGE-based message passing with density-aware scaling
3. **Objective**: Reconstruct hidden geometry/manifold from pure graph structure

<img src="./imgs/framework.png" alt="Framework" />

---

## Experiments

### Experiment 1: KNN vs E-ball Comparison

Compare SimpleScale with different neighborhood construction methods (KNN and e-ball).

```bash
# Single dataset
python -m geoand.cli --dataset moon --K 900

# Full experiment suite
bash task/geoand/scripts/run_knn_eball.sh
```

Each batch creates `task/geoand/outputs/<tmux-session>_<YYYYMMDD_HHMM>/` once and saves
all datasets and seeds underneath it. Outside tmux, the batch name is
`knn_eball`. For example, running the script in a session named `knn_eball`
produces:

```text
task/geoand/outputs/knn_eball_20260907_0944/
├── main-moon-seed0-20260907_0944/
│   ├── moon.log
│   ├── moon.png
│   └── scale_analysis/
├── main-circles-seed0-20260907_0945/
└── main-spiral-seed0-20260907_0946/
```

Dataset directory names include the effective seed (`--seed`, or `runtime.seed`
from the configuration when running `geoand/cli.py` without `--seed`).

Starting the batch again creates a new experiment directory. Name collisions
within the same minute receive `_2`, `_3`, etc., for both experiment and dataset
directories, so previous results are preserved. Background plots stay in their
dataset directory.

A standalone `python -m geoand.cli ...` run creates its own experiment directory
(using `main` outside tmux). To group separate manual commands, pass the same
`--experiment-dir task/geoand/outputs/my_experiment` to each command. Batch scripts pass their
parent directory through `GRAPH_DECODING_EXPERIMENT_DIR`.

**Results** (lower dG is better):

| Dataset | KNN Avg degree | e-ball Avg degree | KNN (dG) | e-ball (dG) | Best |
|---------|----------------|-------------------|----------|-------------|------|
| moon | 1005 | 999 | 0.0864 | 0.0051 | e-ball |
| circles | 1090 | 1067 | 0.5997 | 0.0735 | e-ball |
| spiral | 1041 | 1023.8 | 97.2098 | 1.3757 | e-ball |
| swissroll2d | 753 | 755 | 0.5416 | 0.3908 | e-ball |
| scurve2d | 781 | 774 | 0.0351 | 0.0562 | KNN |
| clusters | 882 | 890 | 1.5990 | 6.5253 | KNN |
| grid | 1502 | 1506 | 0.0623 | 0.0964 | e-ball |
| ring | 744 | 743 | 0.0110 | 0.0189 | KNN |
| line | 1195 | 1204 | 0.0878 | 0.0105 | e-ball |
| wave | 699 | 702 | 11.8006 | 0.3658 | e-ball |

### Experiment 2: GNN Architecture Comparison

Compare different GNN architectures (Proposed, GIN, GAT) for hidden feature recovery.

```bash
cd gnnrecover
bash run_gnn.sh
```

---

## Quick Start

```bash
cd geo-and

# Setup environment
uv venv --python 3.12
uv pip install -r requirements.txt
uv pip install --no-build-isolation -e .   # optional: make geoand importable anywhere
source .venv/bin/activate

# Two core experiments (see reproduction/README.md for acceptance criteria)
bash task/geoand/scripts/run_knn_eball.sh                       # batch protocol (KNN/e-ball families)
.venv/bin/python task/geoand/scripts/run_recovery_comparison.py --gpu 0   # core experiment 1
bash task/downstream_task/run_cuda.sh            # downstream verification round

# Historical GNN comparison (superseded protocol, kept as provenance)
cd gnnrecover && bash run_gnn.sh
```

The full reproduction contract for the two core experiments (geometry recovery
and node classification) lives in [`reproduction/README.md`](reproduction/README.md);
`METHOD_AND_EXPERIMENTS.md` is the complete method-and-experiments handbook.

---

## Structure

```
geo-and/
├── pyproject.toml            # package = geoand (found under task/), console script `geoand`
├── README.md / METHOD_AND_EXPERIMENTS.md / LICENSE / requirements.txt
├── configs/                  # YAML configs (default = uniform L=3)
├── gnnrecover/               # Historical GNN comparison (provenance, superseded protocol)
├── reproduction/             # Cross-task reproduction layer (audit + retrain + scheduler)
└── task/
    ├── geoand/               # Geometry recovery (core experiment 1)
    │   ├── cli.py            # Argument parsing and command dispatch: python -m geoand.cli
    │   ├── compare_recovery.py  # Five-method paired comparison (protocol structural5_lr002_v2)
    │   ├── models/           # simple_scale / uniform_scale / position_mlp / bc_skip / pgnn / baselines
    │   ├── training/         # data (graph construction & features) / features / loop / recovery
    │   ├── evaluation/       # dG metric
    │   ├── visualization/    # plotting library
    │   ├── runtime/          # logging (shared logger), env (seed/device), process, snapshot
    │   ├── data/             # dataset loaders + adult.data
    │   ├── outputs/          # Run artifacts (gitignored)
    │   ├── scripts/          # Thin entries: batch runners, summarizers, visualizers, report
    │   ├── docs/             # Protocol notes, research records, figures
    │   └── tests/            # 64 unit tests
    └── downstream_task/      # Node classification (core experiment 2), same layout
        ├── cli.py            # Thin dispatcher: verify / chain / anchor / report
        ├── data/ models/ training/ evaluation/ runtime/          # shared library (code_sha256-frozen set)
        ├── edge_bce_tuning/ → baselines_bce400/ → pgnn_bce400/   # three-stage retrain chain (protocol owners)
        ├── scripts/          # round entries, reports, make_icml_anchor.py
        ├── tests/ docs/      # tests (incl. port exactness) and round PLAN/RESULTS docs
        └── outputs/          # icml_anchor_20260928 + reference-chain batches (gitignored)
```

---

## Citation

```bibtex
@inproceedings{sato2023graph,
  author    = {Ryoma Sato},
  title     = {Graph Neural Networks can Recover the Hidden Features Solely from the Graph Structure},
  booktitle = {International Conference on Machine Learning, {ICML}},
  year      = {2023},
}
```

## First-layer input ablation (legacy architecture)

`GraphSAGE_SimpleScale` accepts three first-layer input modes. Both density scale
branches continue to receive the same three standardized structural features.

| Mode | First SAGEConv | Input per node |
|------|----------------|----------------|
| `global` (legacy input) | 2 → 128 | Integer-truncated undirected average degree, node count |
| `local` | 3 → 128 | Spectral score, undirected degree, clustering coefficient |
| `global_local` (default) | 5 → 128 | Global and structural features concatenated |

Here `local` names the existing per-node structural descriptors. The spectral
score (`pr` in the source) is a normalized dominant eigenvector of the weighted
adjacency transpose, clipped and standardized; it is not standard PageRank and
is not strictly local. The KNN degree and clustering descriptors use the
symmetrized graph, while message passing retains the original directed KNN edges.

For constant global inputs, mean aggregation produces the same first-layer
embedding for all nodes with incoming neighbors. The first density scale branch
then introduces node differences; layers 2 and 3 can aggregate those differences.
Zero-in-degree nodes are an exception to the first-layer equality. Local inputs
allow layer 1 to aggregate varying structural descriptors immediately.

```bash
# Replace the two global inputs with the existing three structural features.
.venv/bin/python -m geoand.cli --architecture legacy --dataset moon --K 900 --input-features local

# Compare all three modes on exactly the same graphs and train/test split.
.venv/bin/python -m geoand.cli --architecture legacy --dataset moon --K 900 --seed 0 --compare-input-features

# Small CPU comparison; --no-viz skips all plotting and background workers.
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 \
  .venv/bin/python -m geoand.cli --architecture legacy --dataset moon --n 300 --K 30 \
  --epochs 100 --seed 0 --device cpu --compare-input-features --no-viz
```

The YAML equivalent for a single mode is `model.input_features: local`.
`--compare-input-features` overrides the single-mode selection. Each run saves
`run_config.yaml` and `metrics.csv`, with separate rows for each input mode and
graph type. In comparison mode, plots are placed under `global/`, `local/`, and
`global_local/`; scale plots are separated by graph type.

`dG_all`, `dG_train`, and `dG_test` report rotation/reflection-invariant mean
squared reconstruction error on their respective node sets (lower is better).
Each metric independently optimizes its orthogonal alignment. Test nodes remain
in the graph, but their coordinates are excluded from the training loss: this
is a transductive reconstruction experiment, not generalization to unseen graphs.
All variants now evaluate the final updated model with dropout disabled. Older
scores used the last training forward pass with dropout active, so rerun the
`global` baseline when comparing with the new modes.

Graph construction, structural feature preprocessing, scale branches, optimizer,
and train indices are shared across modes. The random seed is reset before each
model, but different input dimensions change parameter counts and the sequence
of sampled initial weights. Repeat across seeds (e.g. 0–4) and datasets; a single
small run is not evidence that one mode is generally better. Raw global feature
scales are retained for baseline compatibility, so this comparison changes both
available information and input magnitude.

Run the targeted checks with:

```bash
.venv/bin/python -m unittest discover -s tests -v
```

### Full comparison using the original batch protocol

The input ablation now uses `task/geoand/scripts/run_knn_eball.sh` directly, sharing its original
11 dataset/K pairs and five default seeds (0–4). The script explicitly reads
`configs/default.yaml`: requested n=5000, train_ratio=0.7, epochs=100,
lr=0.002, E-ball percentile=5.0 and scaling_factor=2.7. Existing dataset loaders
produce n=4900 for grid and n=2490 for adult; the per-run metrics record actual n.

```bash
# Print the 55 dataset/seed commands without creating directories or training.
bash task/geoand/scripts/run_knn_eball.sh --architecture legacy --compare-input-features --no-viz --dry-run

# Full suite: 11 datasets × 5 seeds × 2 graph types × 3 inputs = 330 fits.
GPU=0 bash task/geoand/scripts/run_knn_eball.sh --architecture legacy --compare-input-features --no-viz

# The same full-scale protocol with only seed 0, or only local inputs.
GPU=0 bash task/geoand/scripts/run_knn_eball.sh --architecture legacy --compare-input-features --no-viz --seed 0
GPU=0 bash task/geoand/scripts/run_knn_eball.sh --architecture legacy --input-features local --no-viz
```

`--config` selects another YAML explicitly. `SEEDS="0 1"` also overrides the
seed list; `--seed` takes precedence over that environment variable. Without
input-mode flags, the script retains the default global-input experiment.
`--no-viz` only skips plotting. CPU thread limits may be supplied using
`OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS` and `MKL_NUM_THREADS`.

At batch start the script copies the selected YAML to `batch_config.yaml` and
uses that snapshot throughout. Each dataset/seed comparison reuses exactly the
same graph tensors, three structural features, training indices and optimizer
settings across modes. Each mode saves `training_eball.csv` and
`training_knn.csv`; `train_dG_dropout` is the stochastic training loss before
that epoch's parameter update, distinct from final evaluation-mode metrics.

After each dataset/seed comparison, the batch refreshes:

- `all_metrics.csv`: all completed fits and their run directories.
- `summary.csv`: per-dataset/graph/input means, sample standard deviations and
  seed counts; one-seed standard deviations are undefined.
- `paired_deltas.csv`: per-seed input-variant minus global-baseline differences,
  summarized by dataset and graph; a negative mean favors the variant.
- `batch_status.txt`: `running`, `complete`, or a failure exit code.

The final comparison validates the expected fit count before marking completion.
You can also refresh a summary manually:

```bash
.venv/bin/python task/geoand/scripts/summarize_input_ablation.py task/geoand/outputs/YOUR_BATCH
```

The earlier n=300, K=30 smoke comparison changed both sample count and K/n
(10%, versus 18% for the full moon setup). It cannot isolate a sample-size effect.
The full suite aligns the original protocol but still does not isolate why a
variant changes performance. Potential explanations include optimization under
a fixed 100-epoch budget, initialization/input magnitude, repeated use of the
same structural features in multiplicative branches, and neighborhood averaging.
Treat these as hypotheses until supported by controlled follow-up experiments.

### GraphSAGE depth ablation

The original model has **3 GraphSAGE convolutions**, followed by the
64→32→2 output MLP. `model.num_layers` (default 3) or `--num-layers` controls
the number of actual neighbor-aggregating `SAGEConv` operations.

This depth comparison keeps the first two structural scale branches, the two
original Dropout(0.3) sites and the output MLP. By default, each added hidden
GraphSAGE layer also gets its own structural scale branch. Let `S(a,b)` mean SAGEConv(a,b) and
`L(a,b)` mean a pointwise Linear(a,b) without neighbor aggregation. With the
five-dimensional `global_local` input, the backbone is:

| GraphSAGE layers | Backbone before the output MLP | Parameters |
|---:|---|---:|
| 1 | S(5,128) → L(128,128) → L(128,64) | 29,346 |
| 2 | S(5,128) → S(128,128) → L(128,64) | 45,730 |
| 3 | S(5,128) → S(128,128) → S(128,64) | 53,922 |
| 4 | S(5,128) → S(128,128) → S(128,128) → S(128,64) | 87,330 |
| 5 | S(5,128) → S(128,128) → S(128,128) → S(128,128) → S(128,64) | 120,738 |

The first two blocks retain their density scaling, LeakyReLU and configurable dropout in
all variants, including when the second block is pointwise at depth 1.
Each additional 128-channel graph convolution now computes
`LeakyReLU(SAGEConv(h, edges) * (1 + Linear_3_to_128(density)))`, with its own
learnable Linear weights and bias. By default, only the first two blocks use
dropout, reproducing prior experiments. Set `model.dropout_extra_layers: true`
(or `--dropout-extra-layers`) to apply dropout after every extra 128-channel
activation; `model.dropout_p` / `--dropout-p` sets the shared probability.
`model.scale_extra_layers: false` or `--no-scale-extra-layers` reproduces the
previous depth experiment (86,818 / 119,714 parameters at depths 4 / 5).
Depths 1 / 2 / 3 are unaffected by this option; depth 5 has four density gates. The final 64-channel block has LeakyReLU, then the unchanged output
MLP. Thus shallow variants keep pointwise processing while reducing graph
propagation; they are not models with only one/two total neural network layers.

The original three-layer model is initialized first. Its shared base-layer weights
and the initial training RNG state are identical across depths. Extra-gate
initialization is depth-dependent; additional dropout sites consume more random
draws during training. A removed graph
convolution becomes a linear map initialized with W_neighbor + W_self and the
original bias, equivalent initially to SAGE on self-loop-only edges. Additional
convolutions use the existing weight standard deviation of 1e-3. Extra gates
are initialized after all extra convolutions, so toggling their presence keeps
every shared parameter and the initial training RNG state identical. The new
gates use the same Linear initialization as the original gates. Depth 3 keeps
exact checkpoint keys, initialization and forward behavior for every input mode.

```bash
# Single graph/dataset experiment, sharing graph tensors and the split across depths.
.venv/bin/python -m geoand.cli --architecture legacy --no-dropout-extra-layers \
  --dataset moon --K 900 --input-features global_local \
  --compare-depths 1 2 3 4 5 --no-viz

# Full original batch protocol: 11 datasets × 5 seeds × 2 graphs × 5 depths = 550 fits.
GPU=1 bash task/geoand/scripts/run_knn_eball.sh --architecture legacy --no-dropout-extra-layers \
  --input-features global_local \
  --compare-depths 1 2 3 4 5 --no-viz

# Also compare scaling against a completed older depth batch, pairing dataset/seed/graph/depth.
GPU=1 bash task/geoand/scripts/run_knn_eball.sh --architecture legacy --no-dropout-extra-layers \
  --input-features global_local --scale-extra-layers \
  --compare-depths 1 2 3 4 5 --no-viz --reference-dir task/geoand/outputs/PREVIOUS_DEPTH_BATCH

# Inspect commands without starting training.
bash task/geoand/scripts/run_knn_eball.sh --architecture legacy --no-dropout-extra-layers \
  --input-features global_local \
  --compare-depths 1 2 3 4 5 --no-viz --dry-run

# Train one particular legacy depth explicitly; the project default is uniform depth 3.
.venv/bin/python -m geoand.cli --architecture legacy --input-features global_local --num-layers 4
```

Depth comparisons must include 3 as the reference. Compare depth and input
features in separate runs so each experiment varies one selected factor.
All original dataset/K pairs, requested n=5000, 70% training nodes, 100 epochs,
lr=0.002 and E-ball settings are retained in the full batch. Actual grid/adult
sizes follow the original loaders. `--no-viz` skips per-run reconstruction
plots; the final batch still generates the depth comparison figures.

Each dataset/seed directory contains `depth_1/` through `depth_5/`, per-depth
training loss CSVs and a shared `metrics.csv` recording depth, extra-layer scaling,
number of density gates, dropout probability/placement/site count, parameter count,
training time and all/train/test dG. After each completed dataset/seed comparison,
the batch refreshes `all_metrics.csv`, `depth_summary.csv` and
`paired_depth_deltas.csv`; negative paired differences favor that depth over 3.
At successful completion it also writes `depth_comparison.md`,
`depth_dG_all.png/.pdf` and `depth_dG_test.png/.pdf`, then marks
`batch_status.txt` complete. Final means and sample standard deviations are
computed across seeds separately for each dataset and graph.

This compares reconstruction under a fixed training budget. Parameter count
and the number of neighborhood aggregations change with depth; differences may
also reflect convergence and the initialization rule. It does not establish
each depth's optimum after individually tuning hyperparameters. Training times
on a GPU shared with other jobs should not be interpreted as isolated speed
benchmarks.


Depth comparison figures follow `../visualize-skill.md`: E-ball uses blue
circles/solid lines and KNN uses dark-teal squares/dashed lines. Thin curves show
the five-seed means, faint points show individual seeds, and outlined markers
identify the lowest mean. Independent logarithmic y axes expose differences that
were compressed by depth-1 errors; both methods share the same scale within a
dataset. The final panel summarizes best-depth frequency. PNG (300 dpi), PDF and
SVG are exported from unchanged statistics.

Ordinary labels use Arial and mathematical notation uses Computer Modern.
PDF embeds both font subsets; SVG retains text.

With `--reference-dir`, summaries also include `paired_scaling_deltas.csv`,
`scaling_summary.csv` and `scaling_comparison.md`. Negative differences
(new minus old dG) favor the added scaling. The comparison validates per-run
configuration, uses matching seeds, and reports unchanged depths 1–3 as
reproducibility controls. Separate GPU runs need not be bitwise identical.


### Selected three-layer Uniform GraphSAGE

`configs/depth_dropout.yaml` selects `model.architecture: uniform`, implemented
by `GraphSAGE_UniformScale`. Depth L means L complete 128D GraphSAGE blocks,
L independent Linear(3,128) density gates and L Dropout(0.3) sites, including
at depths 1 and 2. The common pointwise output head is Linear128→64→32→2,
with LeakyReLU after its first two linears and no graph aggregation or dropout.
There are no shallow replacement blocks. Input is global + structural 5D.

The completed ablation evaluated depths 1, 2, 3, 4, 5, 6, 8 and 10 in 880 fits
under the 11-dataset, 5-seed, 2-graph protocol. Depths 3 and 4 each achieved the
lowest held-out mean in 7 of 22 dataset/graph conditions. Depth 3 is now the
project default because it matches that win count with 29.7% fewer parameters
and about 31.5% less mean training time than depth 4. All-node and held-out
best-depth selections agree in all 22 conditions. See
`docs/final_3layer_config.md` and `docs/depth_dropout_plan.md`.

The previous architecture remains available as `architecture: legacy`;
metrics and summaries distinguish versions. Uniform depth 3 is a new model,
not the historical baseline. Compare depths within the same architecture.

```bash
# Current default: one three-layer uniform model.
.venv/bin/python -m geoand.cli --config configs/default.yaml

# Full 11-dataset × 5-seed run using the selected model.
GPU=0 bash task/geoand/scripts/run_knn_eball.sh --no-viz

# Reproduce the completed depth ablation.
GPU=2 bash task/geoand/scripts/run_knn_eball.sh --config configs/depth_dropout.yaml \
  --compare-depths 1 2 3 4 5 6 8 10 --no-viz
```

Add `--dry-run` to preview commands without training. Each fresh batch freezes
its executable code, local Adult data, config, fonts and dependency metadata;
training uses the snapshot. With a fixed seed, common uniform block prefixes
(including gates), the MLP head and initial training RNG state match across
depths. Dropout draws grow with depth; GPU training need not be bitwise identical.
Old-versus-uniform differences also include backbone/head changes and cannot
be attributed solely to dropout or scaling.

### GAT / Proposed / GIN versus uniform / bc_skip (100 steps)

The `gnnrecover` baselines are available in `geoand/models/baselines.py + geoand/training/recovery.py` and through
`python -m geoand.cli --config configs/{gat,gin,proposed}.yaml`. The current protocol
`structural5_lr002_v2` uses Adam lr=0.002 and 100 epochs/iterations for **all five
methods**, and fixed 5D global+structural inputs for GAT/GIN, exactly matching
uniform's tensor: integer-truncated undirected average degree, node count,
standardized spectral score, degree and clustering coefficient. There are no
random node identifiers or per-epoch input resampling. GAT/GIN retain their
three-layer hidden architectures, initialization and Dropout(0.5). BCSkip retains
its additional landmark branch; Proposed retains the ICML2023 author method as
implemented in `gnnrecover`, with 500 resampled landmarks and the scalar scale
network. Input identity does not imply identical architectures or dropout.

Proposed retains the original centering `H = I - 11'/n`, eigenvalue scaling
(without square roots), nearest-landmark extension, and finite-max replacement
of unreachable distances. It samples fresh landmarks at each iteration.

For KNN, Proposed uses K in the original scale formula; for E-ball it uses each
node's outgoing degree, following `gnnrecover.reconstruct_full`. GAT/GIN use the same integer-truncated undirected mean degree as uniform. Proposed caches the
fixed stationary score and directed all-pairs weighted shortest paths on CPU;
landmark matrix operations, eigendecomposition and scale-network optimization
run on the selected GPU. Thus it is not an exclusively GPU preprocessing pipeline.
The evaluation uses updated final weights with dropout disabled and the last
sampled landmarks (Proposed) or fixed structural fields (GAT/GIN), unlike the historical script's last training
forward pass. Historical `gnnrecover/results.csv` scores are not directly paired
with these experiments: the graphs, final evaluation and RNG resets differ.

```bash
# Single baseline; same src graph construction, split and dG metrics.
CUDA_VISIBLE_DEVICES=1 .venv/bin/python -m geoand.cli --config configs/gat.yaml --device cuda --no-viz

# Full paired comparison: 11 datasets x 5 seeds x 2 graphs x 5 methods = 550 fits.
.venv/bin/python task/geoand/scripts/run_recovery_comparison.py --gpu 1

# Optional one-seed or one-dataset subset, still at the full 100-step budget.
.venv/bin/python task/geoand/scripts/run_recovery_comparison.py --gpu 1 --seeds 0 --datasets moon

# Refresh partial or completed results while the batch runs.
.venv/bin/python task/geoand/scripts/run_recovery_comparison.py --output task/geoand/outputs/YOUR_BATCH --summarize-only
```

`geoand/compare_recovery.py` constructs targets, the 70% train split, and each graph
only once for all five methods. Requested n=5000, dataset-specific K and E-ball
settings follow `task/geoand/scripts/run_knn_eball.sh`; actual grid/adult sizes follow the loaders.
Both controls are rerun at the shared learning rate 0.002 and 100 epochs.
The earlier `recovery_comparison_20260918_163642` batch used random identifiers
and lr=0.001 for GAT/GIN/Proposed; it was superseded by the v2 protocol and removed during the 2026-09-28 cleanup.
Resume rejects a different protocol, dataset list or seed list. Only training-node
coordinates enter the loss; all/train/test dG use independent orthogonal alignment.

The batch freezes the executable source and writes `batch_protocol.json`,
`batch_status.txt`, and per-dataset/seed `protocol.json`, `metrics.csv`, shared
inputs, training histories and aligned reconstructions. The three imported
baselines also save final checkpoints, sampled inputs and evaluation metadata.
`all_metrics.csv`, `summary.csv`, `paired_deltas.csv` (method minus each control)
and `comparison.md` are refreshed after each dataset/seed completes. Negative
deltas favor the imported method. Summary validation checks matching target,
split and graph hashes. Partial results explicitly include completed seed counts.

Disconnected graphs are retained. If `bc_skip` rejects a graph (notably the
`clusters` dataset), the paired runner records that method/graph in
`unsupported.json` / `unsupported.csv` and continues the other methods. Such
cells are marked unsupported, never assigned a score. Final status is
`complete_with_unsupported` when applicable; completion validates successful
plus explicitly unsupported fits. Unexpected training failures still stop the
batch with a failure status. To continue a stopped batch while preserving
completed dataset/seed cases, use `--output task/geoand/outputs/YOUR_BATCH --resume`.
A resume freezes a new source revision and archives incomplete attempts.

### Five-method reconstruction figures

```bash
.venv/bin/python task/geoand/scripts/visualize_recovery_comparison.py \
  task/geoand/outputs/recovery_structural5_lr002_20260920_174242 --seed 0
```

This follows `task/geoand/scripts/visualize_bc_skip_reconstruction.py` styling and reads saved
coordinates directly, without regenerating targets or retraining. Each dataset
has E-ball/KNN rows and GT/Uniform/BCSkip/GAT/Proposed/GIN columns. Both PNG and
PDF are exported, with one overview per graph and view mode. `shared` uses the
same GT-derived limits and central 97% GT-node subset across methods, reporting
points outside the view. `full` shows all nodes with independent equal-aspect
limits and extent labels, so large errors and collapsed shapes remain visible.
All/test dG values are recomputed and verified against the selected seed's logs;
they never use cropped points or across-seed averages. The HTML index, figures
and verification CSV are under `<batch>/reconstruction_comparison/seed0/`.
