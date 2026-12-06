#!/usr/bin/env bash
# Install inference dependencies without altering .venv or loading the GPU.
set -euo pipefail
script_path="$(readlink -f -- "${BASH_SOURCE[0]}")"
implementation_dir="$(cd -- "$(dirname -- "$script_path")/.." && pwd)"
cd "$implementation_dir"
export UV_CACHE_DIR="${UV_CACHE_DIR:-$implementation_dir/.cache/uv}"
if [[ ! -d .venv-vllm ]]; then
    uv venv --python 3.12 .venv-vllm
fi
uv pip install --python .venv-vllm/bin/python -r requirements-vllm.txt
uv pip freeze --python .venv-vllm/bin/python > environment.vllm.freeze.txt
echo "vLLM ready. Use --generation-backend vllm on a new experiment or comparison."
