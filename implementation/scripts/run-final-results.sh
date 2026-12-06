#!/usr/bin/env bash
# Prepare or execute one GEPA run per PLUS dataset, or report saved final metrics.
set -euo pipefail
script_path="$(readlink -f -- "${BASH_SOURCE[0]}")"
implementation_dir="$(cd -- "$(dirname -- "$script_path")/.." && pwd)"
cd "$implementation_dir"
export UV_CACHE_DIR="${UV_CACHE_DIR:-$implementation_dir/.cache/uv}"
export HF_HOME="${HF_HOME:-$implementation_dir/.cache/huggingface}"
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
exec uv run --no-project --python "$implementation_dir/.venv/bin/python" \
    python -m experiment.final_runs "$@"
