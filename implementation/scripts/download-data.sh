#!/usr/bin/env bash
# Fetch the authors' released PLUS data, preserving their files and splits.
set -euo pipefail

script_path="$(readlink -f -- "${BASH_SOURCE[0]}")"
implementation_dir="$(cd -- "$(dirname -- "$script_path")/.." && pwd)"
export UV_CACHE_DIR="${UV_CACHE_DIR:-$implementation_dir/.cache/uv}"
if [[ ! -x "$implementation_dir/.venv/bin/gdown" ]]; then
    echo "Error: run implementation/scripts/setup-env.sh first." >&2
    exit 1
fi

mkdir -p "$implementation_dir/data/upstream"
uv run --no-project --python "$implementation_dir/.venv/bin/python" gdown \
    --folder 'https://drive.google.com/drive/folders/17j7tCqWtvOS_4jx9K8ZaoT2cM3mEjk4E' \
    --output "$implementation_dir/data/upstream/"
uv run --no-project --python "$implementation_dir/.venv/bin/python" \
    python "$implementation_dir/scripts/inventory-data.py"
