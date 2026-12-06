#!/usr/bin/env bash
# Stage an isolated benchmark on small; a working NVIDIA driver is not needed.
# Safe to rerun after an interrupted transfer. No GPU benchmark is started.
set -euo pipefail
script_path="$(readlink -f -- "${BASH_SOURCE[0]}")"
implementation_dir="$(cd -- "$(dirname -- "$script_path")/.." && pwd)"
source_run="${1:-$implementation_dir/outputs/uf-p2-gepa-full-data-full-history-42}"
source_run="$(realpath -- "$source_run")"
bundle_dir="$implementation_dir/outputs/vllm-small-benchmark-setup"
python="$implementation_dir/.venv/bin/python"

mkdir -p "$bundle_dir"
if [[ ! -f "$bundle_dir/requests.json" ]]; then
    "$python" "$implementation_dir/scripts/prepare-vllm-benchmark.py" \
        --from-run "$source_run" --output "$bundle_dir/requests.json" --examples 32
fi
# An interrupted setup reuses the same frozen requests, not a later sample.
model_path="$("$python" - "$bundle_dir/requests.json" "$source_run" <<'PY'
import json
from pathlib import Path
import sys
packet = json.loads(Path(sys.argv[1]).read_text())
if packet["source_run"] != sys.argv[2]:
    raise SystemExit("Existing setup bundle belongs to another run; use a separate bundle directory.")
print(packet["model_source"])
PY
)"

ssh small 'mkdir -p "$HOME/cs329h-vllm-benchmark/model"'
rsync -aL --partial --info=progress2 "$model_path/" small:cs329h-vllm-benchmark/model/
rsync -aL "$implementation_dir/scripts/benchmark-small-vllm.py" \
    "$bundle_dir/requests.json" "$implementation_dir/environment.vllm.freeze.txt" \
    small:cs329h-vllm-benchmark/
ssh small 'set -eu
    cd "$HOME/cs329h-vllm-benchmark"
    uv_bin="$HOME/.local/bin/uv"
    if [ ! -x "$uv_bin" ]; then uv_bin="$(command -v uv)"; fi
    if [ ! -d .venv ]; then "$uv_bin" venv --python 3.12 .venv; fi
    "$uv_bin" pip sync --python .venv/bin/python environment.vllm.freeze.txt
    .venv/bin/python benchmark-small-vllm.py --check-only
    "$uv_bin" pip check --python .venv/bin/python
'
echo 'Setup complete. Once nvidia-smi works on small, run:'
echo "ssh small 'cd ~/cs329h-vllm-benchmark && .venv/bin/python benchmark-small-vllm.py'"
