#!/usr/bin/env bash
# UF-P2 with PRISM's GEPA settings and the dataset's 50-word PLUS summary task.
set -euo pipefail
script_path="$(readlink -f -- "${BASH_SOURCE[0]}")"
implementation_dir="$(cd -- "$(dirname -- "$script_path")/.." && pwd)"

output="$implementation_dir/outputs/uf-p2-gepa-plus-paper-42-$(date -u +%Y%m%dT%H%M%SZ)"
prepare_only=false
arguments=("$@")
for ((index=0; index<${#arguments[@]}; index++)); do
    case "${arguments[index]}" in
        --output) output="${arguments[index+1]}" ;;
        --output=*) output="${arguments[index]#--output=}" ;;
        --prepare-only) prepare_only=true ;;
    esac
done
# This CPU-only helper attaches to the run once MLflow metadata appears. Keeping
# it outside the trainer also lets it attach to already-running experiments.
if [[ "$prepare_only" == false && -n "${MLFLOW_TRACKING_URI:-}" && "${CS329H_MLFLOW_ENABLED:-1}" != 0 ]]; then
    (
        cd "$implementation_dir"
        mkdir -p -- "$(dirname -- "$output")"
        exec "$implementation_dir/.venv/bin/python" "$implementation_dir/scripts/upload-prompts.py" \
            "$output" --watch 10 --owner-pid "$$" > "$output-prompt-uploads.log" 2>&1
    ) &
fi

# GEPA selects on each round's 256 training rollout rows and their reward pairs,
# as PLUS's PPO step does; the official test rows are scored once, after the
# final round. 2,090 metric calls = the incumbent plus seven 256-row
# challengers and their screens: 8 * 256 + 7 * (2 * 3).
exec "$implementation_dir/scripts/run-experiment.sh" \
    --dataset uf-p-2 \
    --evaluation-pair eval \
    --method gepa \
    --search-objective log_probability \
    --protocol plus-paper \
    --summary-task-version fixed-v1 \
    --output "$output" \
    --generation-backend vllm \
    --summary-temperature 1.0 \
    --summary-top-p 1.0 \
    --summary-top-k -1 \
    --reflection-temperature 1.0 \
    --reflection-top-p 1.0 \
    --reflection-top-k -1 \
    --summary-batch-size 64 \
    --vllm-max-num-seqs 8 \
    --vllm-max-num-batched-tokens 16384 \
    --vllm-memory-fraction 0.45 \
    --vllm-python "$implementation_dir/.venv-vllm/bin/python" \
    --seed 42 \
    --split-seed 42 \
    --deterministic \
    --train-limit 0 \
    --validation-limit 0 \
    --validation-fraction 0 \
    --epochs 1 \
    --batch-size 256 \
    --rollout-batch-size 256 \
    --rm-scheduler plus \
    --selection-source rollout \
    --max-metric-calls 2090 \
    --max-proposals 0 \
    --learning-rate 9e-6 \
    --max-input-tokens 15360 \
    --max-reward-tokens 16384 \
    --summary-tokens 256 \
    --reflection-tokens 2048 \
    --reflection-minibatch-size 3 \
    --summarizer Qwen/Qwen2.5-3B-Instruct \
    --reward-model Qwen/Qwen2.5-0.5B-Instruct \
    --device cuda \
    --evaluate-test \
    "$@"
