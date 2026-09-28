#!/usr/bin/env bash
# Run from any directory. Each invocation requires a new TAG; preserves old outputs.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
TASK="${1:-all}"
TAG="${TAG:-$(date +%Y%m%d_%H%M%S)}"
GPU="${GPU:-0}"
PY="$PWD/.venv/bin/python"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONDONTWRITEBYTECODE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
case "$TASK" in all|geometry|downstream) ;; *) echo 'Usage: bash reproduction/run_core.sh [all|geometry|downstream]' >&2; exit 2;; esac
if [[ "$TASK" == all || "$TASK" == geometry ]]; then
    GEO="task/geoand/outputs/core_geometry_${TAG}"
    "$PY" task/geoand/scripts/run_recovery_comparison.py --gpu "$GPU" --output "$GEO"
    "$PY" task/geoand/scripts/visualize_recovery_comparison.py "$GEO" --seed 0
fi
if [[ "$TASK" == all || "$TASK" == downstream ]]; then
    BC="task/downstream_task/outputs/core_geoand_${TAG}"
    BASE="task/downstream_task/outputs/core_baselines_${TAG}"
    FINAL="task/downstream_task/outputs/core_downstream_${TAG}"
    # The non-trainable ICML representation is reused and its probes re-fitted/verified.
    # All nine trainable methods in the requested tables are trained afresh.
    "$PY" task/downstream_task/edge_bce_tuning/run_experiment.py --output "$BC" \
        --variants edge_lr004 --checkpoints 400 --gpus "$GPU"
    "$PY" task/downstream_task/baselines_bce400/run_experiment.py --output "$BASE" \
        --reference "$BC" --checkpoints 400 --gpus "$GPU"
    "$PY" task/downstream_task/pgnn_bce400/run_experiment.py --output "$FINAL" \
        --reference "$BASE" --variants pgnn_native_edge --checkpoints 400 --gpus "$GPU"
    "$PY" - "$FINAL" <<'PY'
import json,sys
from pathlib import Path
p=Path(sys.argv[1]); c=json.loads((p/'completion.json').read_text())
assert c['completed']==c['expected']==120 and c['failure_count']==0 and c['audit_passed'],c
print('Verified completion:',p)
PY
fi
