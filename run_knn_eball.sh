#!/bin/bash

set -e

# Change to the script's directory
cd "$(dirname "$0")"

# Use the project venv (torch + PyG installed there)
PY="${PYTHON:-.venv/bin/python}"

# GPU to use (override: GPU=1 bash run_knn_eball.sh)
export CUDA_VISIBLE_DEVICES="${GPU:-0}"

# Seeds to run (override: SEEDS="0 1" bash run_knn_eball.sh)
SEEDS="0 1 2 3 4"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --seed)
            if [[ $# -lt 2 ]]; then
                echo "--seed requires a value"
                exit 1
            fi
            SEEDS="$2"
            shift 2
            ;;
        *)
            echo "Unknown argument: $1"
            exit 1
            ;;
    esac
done

# Reserve one parent directory for every dataset and seed in this invocation.
GRAPH_DECODING_EXPERIMENT_DIR="$(PYTHONPATH="src${PYTHONPATH:+:$PYTHONPATH}" "$PY" -c \
    'from utils.logging import create_experiment_dir; print(create_experiment_dir(fallback_name="knn_eball"))')"
export GRAPH_DECODING_EXPERIMENT_DIR
echo ">>> Experiment output: $GRAPH_DECODING_EXPERIMENT_DIR"

# dataset:K pairs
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

for SEED in $SEEDS; do
    echo "=================================================================="
    echo ">>> SEED=$SEED  start: $(date '+%F %T')"
    echo "=================================================================="
    for pair in "${DATASETS[@]}"; do
        ds="${pair%%:*}"
        K="${pair##*:}"
        echo "--- [seed=$SEED] $ds (K=$K): $(date '+%F %T') ---"
        "$PY" src/main.py --dataset "$ds" --K "$K" --seed "$SEED" --device cuda
    done
done

echo "=================================================================="
echo ">>> ALL DONE: $(date '+%F %T')"
echo "=================================================================="
