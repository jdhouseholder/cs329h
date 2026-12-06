#!/usr/bin/env bash
# Fresh ten-round GEPA run using the previous run's saved full-history inputs.
# Stop the existing GPU run before launching this script.
set -euo pipefail
script_path="$(readlink -f -- "${BASH_SOURCE[0]}")"
implementation_dir="$(cd -- "$(dirname -- "$script_path")/.." && pwd)"
source_run="$implementation_dir/outputs/uf-p2-gepa-full-history-10rounds"

exec "$implementation_dir/scripts/run-experiment.sh" \
    --dataset uf-p-2 \
    --method gepa \
    --prompt0 "$source_run/seed-instruction.txt" \
    --history-bundle "$source_run/history-bundle.json" \
    --output "$implementation_dir/outputs/uf-p2-gepa-full-history-vllm-10rounds" \
    --generation-backend vllm \
    --summary-batch-size 64 \
    --vllm-max-num-seqs 8 \
    --vllm-max-num-batched-tokens 16384 \
    --vllm-memory-fraction 0.45 \
    --seed 42 \
    --split-seed 42 \
    --deterministic \
    --train-limit 1024 \
    --validation-limit 256 \
    --validation-fraction 0.1 \
    --rounds 10 \
    --epochs 1 \
    --batch-size 128 \
    --rm-scheduler plus \
    --max-metric-calls 2048 \
    --learning-rate 9e-6 \
    --max-input-tokens 30720 \
    --max-reward-tokens 16384 \
    --summary-tokens 256 \
    --reflection-tokens 2048 \
    --reflection-minibatch-size 1 \
    --summarizer Qwen/Qwen2.5-3B-Instruct \
    --reward-model Qwen/Qwen2.5-0.5B-Instruct \
    --device cuda \
    "$@"
