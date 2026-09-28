#!/usr/bin/env bash
set -euo pipefail
downstream_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
project_dir="$(dirname -- "$downstream_dir")"
export CUDA_VISIBLE_DEVICES="${DOWNSTREAM_GPU:-3}"
export CUBLAS_WORKSPACE_CONFIG=:4096:8
exec "$project_dir/.venv/bin/python" "$downstream_dir/run_verification.py" --device cuda "$@"
