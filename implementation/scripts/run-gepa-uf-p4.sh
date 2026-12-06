#!/usr/bin/env bash
# UF-P4 with PRISM's GEPA settings and the dataset's 50-word PLUS summary task.
set -euo pipefail
script_path="$(readlink -f -- "${BASH_SOURCE[0]}")"
implementation_dir="$(cd -- "$(dirname -- "$script_path")/.." && pwd)"

# UF-P4: 40,000 train / 2,000 test rows; 156 rollouts, 39,936 exposures.
# GEPA selects on each round's 256 training rollout rows; test is scored once
# after the final round. The incumbent plus seven 256-row challengers:
# 8 * 256 + 7 * (2 * 3) = 2,090 calls, with no separate attempt cap.
# Sample both summaries and reflections while optimizing log probability.
# Reflection uses the same built-in meta-prompt and system prompt as UF-P2 and PRISM.
exec "$implementation_dir/scripts/run-gepa-uf-p2.sh" \
    --dataset uf-p-4 \
    --evaluation-pair eval \
    --summary-task-version fixed-v1 \
    --search-objective log_probability \
    --summary-temperature 1.0 \
    --reflection-temperature 1.0 \
    --selection-source rollout \
    --max-metric-calls 2090 \
    --max-proposals 0 \
    --output "$implementation_dir/outputs/uf-p4-gepa-logp-sampled-50w-42-$(date -u +%Y%m%dT%H%M%SZ)" \
    "$@"
