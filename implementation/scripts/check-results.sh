#!/usr/bin/env bash
# Read the latest batch without loading models or changing its state.
set -euo pipefail
script_path="$(readlink -f -- "${BASH_SOURCE[0]}")"
implementation_dir="$(cd -- "$(dirname -- "$script_path")/.." && pwd)"
cd "$implementation_dir"
export UV_CACHE_DIR="${UV_CACHE_DIR:-$implementation_dir/.cache/uv}"
exec uv run --no-project --python "$implementation_dir/.venv/bin/python" \
    python -m experiment.status "$@"
