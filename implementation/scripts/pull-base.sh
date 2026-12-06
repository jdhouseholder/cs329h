#!/usr/bin/env bash
# Check the source copies included in this repository (legacy command name).
set -euo pipefail

script_path="$(readlink -f -- "${BASH_SOURCE[0]}")"
implementation_dir="$(cd -- "$(dirname -- "$script_path")/.." && pwd)"

for source in upstream-sources.json plus/pyproject.toml plus/openrlhf/__init__.py gepa/pyproject.toml gepa/src/gepa/__init__.py; do
    if [[ ! -f "$implementation_dir/$source" ]]; then
        echo "Error: bundled source $source is missing; restore it from this repository." >&2
        exit 1
    fi
done

echo "PLUS and GEPA sources are included in this repository."
