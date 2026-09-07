#!/bin/bash

# Percolation experiment: sweep e-ball percentile p and observe its effect on dG
# Runs on the moon dataset inside a tmux session named with a timestamp.
# All artifacts go to outputs/<tmux-session>_<time>/test_percolation-<dataset>-seed<N>-<time>/.

set -e

cd "$(dirname "$0")"

# ------------------------- Arguments -------------------------
DATASET="moon"
N=5000
MIN_P=0.1
MAX_P=30.0
STEP_P=0.1
SEED=0

while [[ $# -gt 0 ]]; do
    case "$1" in
        --dataset)   DATASET="$2"; shift 2 ;;
        --n)         N="$2"; shift 2 ;;
        --min_p)     MIN_P="$2"; shift 2 ;;
        --max_p)     MAX_P="$2"; shift 2 ;;
        --step_p)    STEP_P="$2"; shift 2 ;;
        --seed)      SEED="$2"; shift 2 ;;
        --help|-h)
            echo "Usage: bash run_percolation_moon.sh [--dataset moon] [--n 5000] [--min_p 0.1] [--max_p 30.0] [--step_p 0.1] [--seed 0]"
            exit 0 ;;
        *) echo "Unknown argument: $1"; exit 1 ;;
    esac
done

# ------------------------- Environment -------------------------
if [[ ! -f ".venv/bin/python" ]]; then
    echo "[setup] Creating virtual environment with uv..."
    uv venv --python 3.12
    uv pip install -r requirements.txt
fi
PY=".venv/bin/python"

# ------------------------- tmux session and run folder -------------------------
TS="$(date +%Y%m%d_%H%M%S)"
SESSION="percolation_${DATASET}_${TS}"
OUT_DIR="$(PYTHONPATH="src${PYTHONPATH:+:$PYTHONPATH}" "$PY" -c \
    'import sys; from utils.logging import create_experiment_dir, make_run_dir; print(make_run_dir(dataset_name=sys.argv[2], script_name="test_percolation", seed=int(sys.argv[3]), experiment_dir=create_experiment_dir(session_name=sys.argv[1])))' \
    "$SESSION" "$DATASET" "$SEED")"

# caffeinate keeps the machine awake while training inside tmux
CMD="caffeinate -dims $PY tools/test_percolation.py --dataset $DATASET --n $N --min_p $MIN_P --max_p $MAX_P --step_p $STEP_P --seed $SEED --output_dir $OUT_DIR 2>&1 | tee -a $OUT_DIR/console.log"

tmux new-session -d -s "$SESSION" "cd $(pwd) && $CMD; echo '=== DONE, press Enter to close ==='; read"

echo "Started tmux session: $SESSION"
echo "Run folder:           $OUT_DIR"
echo "Attach with:          tmux attach-session -t $SESSION"
echo "List all:             tmux ls"
echo "Live results:         cat $OUT_DIR/percolation_log.json | tail -30"
