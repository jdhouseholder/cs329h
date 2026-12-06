#!/usr/bin/env bash
# Install a single-device environment for PLUS models + GEPA, without PPO.
set -euo pipefail

script_path="$(readlink -f -- "${BASH_SOURCE[0]}")"
implementation_dir="$(cd -- "$(dirname -- "$script_path")/.." && pwd)"
cd "$implementation_dir"
export UV_CACHE_DIR="${UV_CACHE_DIR:-$implementation_dir/.cache/uv}"

if ! command -v uv >/dev/null 2>&1; then
    echo "Error: uv is required." >&2
    exit 1
fi
"$implementation_dir/scripts/pull-base.sh"

if [[ ! -d .venv ]]; then
    uv venv --python 3.12 .venv
fi
uv run --no-project --python "$implementation_dir/.venv/bin/python" python -c \
    'import sys; assert sys.version_info[:2] == (3, 12), "This setup requires Python 3.12"'

# Blackwell (RTX 5090) requires a compatible CUDA build, not the older PLUS stack.
uv pip install --python .venv/bin/python torch==2.7.1 \
    --index-url https://download.pytorch.org/whl/cu128
uv pip install --python .venv/bin/python -r requirements.txt
# Dependencies above cover the model/loss path. Full OpenRLHF adds unused PPO,
# distributed training, and compiled attention packages.
uv pip install --python .venv/bin/python --no-deps --no-build-isolation -e ./plus -e ./gepa

uv run --no-project --python "$implementation_dir/.venv/bin/python" python "$implementation_dir/scripts/smoke.py"
uv pip freeze --python .venv/bin/python > environment.freeze.txt
echo "Environment ready. Next: ./implementation/scripts/download-data.sh (from the workspace root)."
