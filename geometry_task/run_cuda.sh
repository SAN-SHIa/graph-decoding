#!/usr/bin/env bash
set -euo pipefail
geometry_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
project_dir="$(dirname -- "$geometry_dir")"
export CUDA_VISIBLE_DEVICES="${GEOMETRY_GPU:-3}"
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONDONTWRITEBYTECODE=1
exec "$project_dir/.venv/bin/python" "$geometry_dir/run.py" --device cuda "$@"
