#!/usr/bin/env bash
# Score a frozen checkpoint on PersonalRewardBench PRISM.
set -euo pipefail
script_path="$(readlink -f -- "${BASH_SOURCE[0]}")"
implementation_dir="$(cd -- "$(dirname -- "$script_path")/.." && pwd)"
cd "$implementation_dir"
export UV_CACHE_DIR="${UV_CACHE_DIR:-$implementation_dir/.cache/uv}"
export HF_HOME="${HF_HOME:-$implementation_dir/.cache/huggingface}"
export TOKENIZERS_PARALLELISM=false
# Configure deterministic cuBLAS before Python can create a CUDA context.
export CUBLAS_WORKSPACE_CONFIG="${CUBLAS_WORKSPACE_CONFIG:-:4096:8}"
exec uv run --no-project --python "$implementation_dir/.venv/bin/python" \
    python -m experiment.personal_reward_bench "$@"
