#!/usr/bin/env bash
# Repeatability/CoT gates, then a matched fixed-prompt versus GEPA comparison.
set -euo pipefail
script_path="$(readlink -f -- "${BASH_SOURCE[0]}")"
implementation_dir="$(cd -- "$(dirname -- "$script_path")/.." && pwd)"
cd "$implementation_dir"
export UV_CACHE_DIR="${UV_CACHE_DIR:-$implementation_dir/.cache/uv}"
export HF_HOME="${HF_HOME:-$implementation_dir/.cache/huggingface}"
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export CUBLAS_WORKSPACE_CONFIG=:4096:8
exec uv run --no-project --python "$implementation_dir/.venv/bin/python" \
    python -m experiment.batch "$@"
