#!/usr/bin/env bash
# Run after generating the ICML anchor; failed stages resume with frozen settings.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONDONTWRITEBYTECODE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY="$PWD/.venv/bin/python"
OUT="$PWD/task/downstream_task/outputs"
ANCHOR="$OUT/extension7_icml_20261103"
BC="$OUT/extension7_geoand_20261103"
BASE="$OUT/extension7_baselines_20261103"
FINAL="$OUT/extension7_final_20261103"
COMMON=(--datasets Computers CS Physics --seeds 0 1 2 --checkpoints 400 --gpus 1 3)

run_stage() {
    local package="$1" destination="$2" reference="$3" expected="$4"
    shift 4
    local resume=()
    if [[ -f "$destination/config.json" ]]; then resume=(--resume); fi
    "$PY" -u "task/downstream_task/$package/run_experiment.py" \
        --output "$destination" --reference "$reference" "${COMMON[@]}" "${resume[@]}" "$@"
    "$PY" - "$destination" "$expected" <<'PY'
import json, sys
from pathlib import Path
p = Path(sys.argv[1])
c = json.loads((p / 'completion.json').read_text())
assert c['completed'] == c['expected'] == int(sys.argv[2]), c
assert c['failure_count'] == 0 and c['audit_passed'], c
print('Verified stage:', p.name, c, flush=True)
PY
}

run_stage edge_bce_tuning "$BC" "$ANCHOR" 18 --variants edge_lr004
run_stage baselines_bce400 "$BASE" "$BC" 81
run_stage pgnn_bce400 "$FINAL" "$BASE" 90 --variants pgnn_native_edge
"$PY" reproduction/downstream_extension_20261103/analyze.py
