#!/usr/bin/env bash
# Diagnose CUDA independently of model loading; stop a hung check automatically.
set -euo pipefail
script_path="$(readlink -f -- "${BASH_SOURCE[0]}")"
implementation_dir="$(cd -- "$(dirname -- "$script_path")/.." && pwd)"
cd "$implementation_dir"
export UV_CACHE_DIR="${UV_CACHE_DIR:-$implementation_dir/.cache/uv}"
export HF_HUB_OFFLINE=1
output_dir="$implementation_dir/outputs/cuda-check-$(date -u +%Y%m%dT%H%M%S%NZ)"
mkdir -p "$output_dir"
echo "CUDA diagnostic log: $output_dir/run.log"
if timeout --signal=TERM --kill-after=5s 45s \
    uv run --no-project --python "$implementation_dir/.venv/bin/python" \
    python -u "$implementation_dir/scripts/check-cuda.py" "$@" 2>&1 | tee "$output_dir/run.log"; then
    echo "CUDA diagnostic passed. Log: $output_dir/run.log"
else
    diagnostic_status=$?
    if [[ "$diagnostic_status" == 124 || "$diagnostic_status" == 137 ]]; then
        echo "CUDA diagnostic timed out. The last START line and stack trace identify the unfinished operation."
    else
        echo "CUDA diagnostic failed (exit $diagnostic_status)."
    fi
    echo "Log: $output_dir/run.log"
    exit "$diagnostic_status"
fi
