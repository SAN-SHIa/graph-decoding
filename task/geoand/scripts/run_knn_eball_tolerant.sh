#!/bin/bash

# Tolerant variant of run_knn_eball.sh: continues when an individual
# dataset fails (e.g. landmark architectures need connected graphs,
# which the E-ball graph of `clusters` is not).
# Usage: bash run_knn_eball_tolerant.sh CONFIG [SEEDS...]

set -uo pipefail

cd "$(dirname "$0")/../../.."

PY="${PYTHON:-.venv/bin/python}"
export CUDA_VISIBLE_DEVICES="${GPU:-0}"
CONFIG="${1:?usage: run_knn_eball_tolerant.sh CONFIG [SEEDS...]}"
shift
SEEDS="${*:-0 1 2 3 4}"

ARCH="$(basename "$CONFIG" .yaml)"

DATASETS=(
    "moon:900"
    "circles:900"
    "spiral:950"
    "swissroll2d:670"
    "scurve2d:730"
    "clusters:770"
    "grid:1280"
    "ring:730"
    "line:1080"
    "wave:650"
    "adult:558"
)

GRAPH_DECODING_EXPERIMENT_DIR="$(PYTHONPATH="$PWD/task${PYTHONPATH:+:$PYTHONPATH}" "$PY" -c \
    'import sys; from geoand.runtime.logging import create_experiment_dir; print(create_experiment_dir(fallback_name=sys.argv[1]))' "knn_eball_${ARCH}")"
export GRAPH_DECODING_EXPERIMENT_DIR
echo ">>> Experiment output: $GRAPH_DECODING_EXPERIMENT_DIR"
cp "$CONFIG" "$GRAPH_DECODING_EXPERIMENT_DIR/batch_config.yaml"
CONFIG="$GRAPH_DECODING_EXPERIMENT_DIR/batch_config.yaml"
PYTHONPATH="$PWD/task${PYTHONPATH:+:$PYTHONPATH}" "$PY" -m geoand.runtime.snapshot "$PWD" "$GRAPH_DECODING_EXPERIMENT_DIR"
TRAIN_ENV=("env" "PYTHONPATH=$GRAPH_DECODING_EXPERIMENT_DIR/source_snapshot/task${PYTHONPATH:+:$PYTHONPATH}")
printf '%s\n' running > "$GRAPH_DECODING_EXPERIMENT_DIR/batch_status.txt"
FAILED_LOG="$GRAPH_DECODING_EXPERIMENT_DIR/failed_runs.txt"
: > "$FAILED_LOG"
trap 'batch_exit=$?; if (( batch_exit != 0 )); then printf "failed (exit %s)\n" "$batch_exit" > "$GRAPH_DECODING_EXPERIMENT_DIR/batch_status.txt"; fi' EXIT

for SEED in $SEEDS; do
    echo ">>> SEED=$SEED start: $(date '+%F %T')"
    for pair in "${DATASETS[@]}"; do
        ds="${pair%%:*}"
        K="${pair##*:}"
        echo ">>> [seed=$SEED] $ds (K=$K): $(date '+%F %T')"
        if ! "${TRAIN_ENV[@]}" "$PY" -m geoand.cli --config "$CONFIG" --dataset "$ds" --K "$K" --seed "$SEED" --device cuda; then
            echo "[seed=$SEED] $ds" >> "$FAILED_LOG"
            echo ">>> [seed=$SEED] $ds FAILED, continuing"
        fi
    done
done

printf '%s\n' complete > "$GRAPH_DECODING_EXPERIMENT_DIR/batch_status.txt"
echo ">>> Failed runs (${ARCH}):"
cat "$FAILED_LOG"
echo ">>> ALL DONE: $(date '+%F %T')"
