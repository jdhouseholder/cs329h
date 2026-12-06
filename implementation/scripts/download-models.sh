#!/usr/bin/env bash
# Cache the two frozen/base models from the plan; no training or GPU allocation.
set -euo pipefail
script_path="$(readlink -f -- "${BASH_SOURCE[0]}")"
implementation_dir="$(cd -- "$(dirname -- "$script_path")/.." && pwd)"
export UV_CACHE_DIR="${UV_CACHE_DIR:-$implementation_dir/.cache/uv}"
export HF_HOME="${HF_HOME:-$implementation_dir/.cache/huggingface}"
uv run --no-project --python "$implementation_dir/.venv/bin/python" python - "$implementation_dir/model-revisions.json" <<'PY'
import json
from pathlib import Path
import sys
from huggingface_hub import snapshot_download

revisions = json.loads(Path(sys.argv[1]).read_text())
for model, revision in revisions.items():
    print(f"Downloading {model} at {revision} (existing cached files are reused)", flush=True)
    path = snapshot_download(model, revision=revision,
                             allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model", "*.jinja"])
    print(f"Cached: {path}", flush=True)
PY
