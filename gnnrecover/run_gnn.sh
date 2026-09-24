#!/bin/bash

# Exit on any error
set -e

# Change to the script's directory
cd "$(dirname "$0")"

PY="${PYTHON:-$(dirname "$0")/../.venv/bin/python}"
SEED=0

while [[ $# -gt 0 ]]; do
    case "$1" in
        --seed)
            if [[ $# -lt 2 ]]; then
                echo "--seed requires a value"
                exit 1
            fi
            SEED="$2"
            shift 2
            ;;
        *)
            echo "Unknown argument: $1"
            exit 1
            ;;
    esac
done

# Array of all dataset names supported by GraphDecoding/src/utils/datasets.py
DATASETS=(
    "moon"
    "circles"
    "spiral"
    "swissroll2d"
    "scurve2d"
    "clusters"
    "grid"
    "ring"
    "line"
    "wave"
    "adult"
)

echo "Starting evaluation on all datasets with seed=$SEED..."

for dataset in "${DATASETS[@]}"
do
    echo ""
    echo ">>> Running dataset: $dataset <<<"
    "$PY" main_all_dataset_gnn.py --dataset "$dataset" --seed "$SEED"
done

echo ""
echo "All datasets processed successfully! Images are saved in the 'imgs' directory."
