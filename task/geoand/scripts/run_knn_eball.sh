#!/bin/bash

set -euo pipefail

# Change to the script's directory.
cd "$(dirname "$0")/../../.."

PY="${PYTHON:-.venv/bin/python}"
export CUDA_VISIBLE_DEVICES="${GPU:-0}"
SEEDS="${SEEDS:-0 1 2 3 4}"
CONFIG="configs/default.yaml"
COMPARE=false
DEPTHS=()
DRY_RUN=false
REFERENCE_DIR=""
EXTRA_ARGS=()
TRAIN_ENTRYPOINT="geoand.cli"
TRAIN_ENV=()
SUMMARY_ROOT="tools"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --seed|--config|--input-features|--num-layers|--dropout-p|--architecture|--pgnn-input)
            if [[ $# -lt 2 || "$2" == --* ]]; then
                echo "$1 requires a value" >&2
                exit 1
            fi
            case "$1" in
                --seed) SEEDS="$2" ;;
                --config) CONFIG="$2" ;;
                --architecture)
                    case "$2" in
                        legacy|uniform|position_mlp|bc_skip|pgnn|gat|gin|proposed) EXTRA_ARGS+=("$1" "$2") ;;
                        *) echo "Unknown architecture: $2" >&2; exit 1 ;;
                    esac
                    ;;
                --pgnn-input)
                    case "$2" in
                        structural|ones) EXTRA_ARGS+=("$1" "$2") ;;
                        *) echo "Unknown pgnn input: $2" >&2; exit 1 ;;
                    esac
                    ;;
                --dropout-p)
                    "$PY" -c 'import sys; p=float(sys.argv[1]); sys.exit(0 if 0 <= p < 1 else "dropout-p must be in [0,1)")' "$2"
                    EXTRA_ARGS+=("$1" "$2")
                    ;;
                --num-layers)
                    [[ "$2" =~ ^[1-9][0-9]*$ ]] || { echo "Invalid depth: $2" >&2; exit 1; }
                    EXTRA_ARGS+=("$1" "$2")
                    ;;
                --input-features)
                    case "$2" in
                        global|local|global_local) EXTRA_ARGS+=("$1" "$2") ;;
                        *) echo "Unknown input features: $2" >&2; exit 1 ;;
                    esac
                    ;;
            esac
            shift 2
            ;;
        --compare-input-features)
            COMPARE=true
            EXTRA_ARGS+=("$1")
            shift
            ;;
        --compare-depths)
            [[ ${#DEPTHS[@]} -eq 0 ]] || { echo "--compare-depths was specified twice" >&2; exit 1; }
            shift
            while [[ $# -gt 0 && "$1" != --* ]]; do
                [[ "$1" =~ ^[1-9][0-9]*$ ]] || { echo "Invalid depth: $1" >&2; exit 1; }
                for prior in "${DEPTHS[@]}"; do
                    [[ "$prior" != "$1" ]] || { echo "Duplicate depth: $1" >&2; exit 1; }
                done
                DEPTHS+=("$1")
                shift
            done
            [[ ${#DEPTHS[@]} -gt 0 ]] || { echo "--compare-depths requires depths" >&2; exit 1; }
            [[ " ${DEPTHS[*]} " == *" 3 "* ]] || { echo "Depths must include baseline 3" >&2; exit 1; }
            EXTRA_ARGS+=(--compare-depths "${DEPTHS[@]}")
            ;;
        --reference-dir)
            [[ $# -ge 2 && "$2" != --* ]] || { echo "$1 requires a value" >&2; exit 1; }
            REFERENCE_DIR="$2"
            shift 2
            ;;
        --no-viz|--scale-extra-layers|--no-scale-extra-layers|--dropout-extra-layers|--no-dropout-extra-layers)
            EXTRA_ARGS+=("$1")
            shift
            ;;
        --dry-run)
            DRY_RUN=true
            shift
            ;;
        *)
            echo "Unknown argument: $1" >&2
            exit 1
            ;;
    esac
done

if $COMPARE && [[ ${#DEPTHS[@]} -gt 0 ]]; then
    echo "Compare depth or input features in one batch, not both" >&2
    exit 1
fi
if [[ ${#DEPTHS[@]} -gt 0 && " ${EXTRA_ARGS[*]} " == *" --num-layers "* ]]; then
    echo "Use either --num-layers or --compare-depths" >&2
    exit 1
fi

SUMMARY_ARGS=()
if [[ -n "$REFERENCE_DIR" ]]; then
    [[ ${#DEPTHS[@]} -gt 0 ]] || { echo "--reference-dir requires --compare-depths" >&2; exit 1; }
    [[ -f "$REFERENCE_DIR/all_metrics.csv" ]] || { echo "Missing reference all_metrics.csv: $REFERENCE_DIR" >&2; exit 1; }
    SUMMARY_ARGS+=(--reference-dir "$REFERENCE_DIR")
fi

[[ -f "$CONFIG" ]] || { echo "Config not found: $CONFIG" >&2; exit 1; }
read -r -a SEED_VALUES <<< "$SEEDS"
[[ ${#SEED_VALUES[@]} -gt 0 ]] || { echo "At least one seed is required" >&2; exit 1; }
for SEED in "${SEED_VALUES[@]}"; do
    [[ "$SEED" =~ ^[0-9]+$ ]] || { echo "Invalid seed: $SEED" >&2; exit 1; }
done

# Keep this single dataset/K list shared by the baseline and input ablation.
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

if ! $DRY_RUN; then
    BATCH_NAME="knn_eball"
    if $COMPARE; then BATCH_NAME="input_ablation"; fi
    if [[ ${#DEPTHS[@]} -gt 0 ]]; then BATCH_NAME="depth_ablation"; fi
    GRAPH_DECODING_EXPERIMENT_DIR="$(PYTHONPATH="$PWD/task${PYTHONPATH:+:$PYTHONPATH}" "$PY" -c \
        'import sys; from geoand.runtime.logging import create_experiment_dir; print(create_experiment_dir(fallback_name=sys.argv[1]))' "$BATCH_NAME")"
    export GRAPH_DECODING_EXPERIMENT_DIR
    echo ">>> Experiment output: $GRAPH_DECODING_EXPERIMENT_DIR"
    # Freeze the supplied configuration for every dataset and seed in this batch.
    cp "$CONFIG" "$GRAPH_DECODING_EXPERIMENT_DIR/batch_config.yaml"
    CONFIG="$GRAPH_DECODING_EXPERIMENT_DIR/batch_config.yaml"
    PYTHONPATH="$PWD/task${PYTHONPATH:+:$PYTHONPATH}" "$PY" -m geoand.runtime.snapshot "$PWD" "$GRAPH_DECODING_EXPERIMENT_DIR"
    TRAIN_ENV=("env" "PYTHONPATH=$GRAPH_DECODING_EXPERIMENT_DIR/source_snapshot/task${PYTHONPATH:+:$PYTHONPATH}")
    SUMMARY_ROOT="$GRAPH_DECODING_EXPERIMENT_DIR/source_snapshot/tools"
    printf '%s\n' running > "$GRAPH_DECODING_EXPERIMENT_DIR/batch_status.txt"
    trap 'batch_exit=$?; if (( batch_exit != 0 )); then printf "failed (exit %s)\n" "$batch_exit" > "$GRAPH_DECODING_EXPERIMENT_DIR/batch_status.txt"; fi' EXIT
fi

for SEED in "${SEED_VALUES[@]}"; do
    echo ">>> SEED=$SEED start: $(date '+%F %T')"
    for pair in "${DATASETS[@]}"; do
        ds="${pair%%:*}"
        K="${pair##*:}"
        command=("${TRAIN_ENV[@]}" "$PY" -m "$TRAIN_ENTRYPOINT" --config "$CONFIG" --dataset "$ds" --K "$K" --seed "$SEED" --device cuda "${EXTRA_ARGS[@]}")
        if $DRY_RUN; then
            printf '%q ' "${command[@]}"
            printf '\n'
            continue
        fi
        echo ">>> [seed=$SEED] $ds (K=$K): $(date '+%F %T')"
        "${command[@]}"
        if $COMPARE; then
            "$PY" "$SUMMARY_ROOT/summarize_input_ablation.py" "$GRAPH_DECODING_EXPERIMENT_DIR"
        elif [[ ${#DEPTHS[@]} -gt 0 ]]; then
            "$PY" "$SUMMARY_ROOT/summarize_depth_ablation.py" "$GRAPH_DECODING_EXPERIMENT_DIR" --depths "${DEPTHS[@]}" "${SUMMARY_ARGS[@]}"
        fi
    done
done

if ! $DRY_RUN; then
    if $COMPARE; then
        "$PY" "$SUMMARY_ROOT/summarize_input_ablation.py" "$GRAPH_DECODING_EXPERIMENT_DIR" \
            --expected-runs "$((${#SEED_VALUES[@]} * ${#DATASETS[@]} * 6))"
    elif [[ ${#DEPTHS[@]} -gt 0 ]]; then
        "$PY" "$SUMMARY_ROOT/summarize_depth_ablation.py" "$GRAPH_DECODING_EXPERIMENT_DIR" --depths "${DEPTHS[@]}" "${SUMMARY_ARGS[@]}" \
            --expected-runs "$((${#SEED_VALUES[@]} * ${#DATASETS[@]} * 2 * ${#DEPTHS[@]}))"
    fi
    printf '%s\n' complete > "$GRAPH_DECODING_EXPERIMENT_DIR/batch_status.txt"
fi

echo ">>> ALL DONE: $(date '+%F %T')"
