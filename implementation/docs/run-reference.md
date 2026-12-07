# Run reference

Run commands from `implementation/` after setting up the training environment. [Training and checkpoint verification](../README.md)

## Release diagnostics

The three reported runs fully evaluated eight prompts per rollout, including the incoming prompt. The winner improved the search objective in 236 of 273 rounds. The CPU trace check verified 593,034 search scores and reconstructed the inputs to 7,217 reflections. [Trace verifier](../scripts/check-paper-runs.py) · [Per-round measurements](../plots/paper-results/training-curves.csv)

On UF-P2 and UF-P4, 99.5% and 99.3% of untied predictions agreed with the model's most frequent choice for the same prompt and response pair across histories. This limits what the UF accuracies show about user-specific decisions. Each PRISM test row has a different target pair. [Per-pair rewards](../plots/paper-results/test-rewards.csv)

To export the CSVs, final prompts and source hashes from your own completed batch, use its prepared manifest.

```sh
.venv/bin/python scripts/plot-paper.py --manifest outputs/final-results/paper-runs.json \
  --release outputs/final-results/release
```

## MLflow tracking

Set `MLFLOW_TRACKING_URI` before launch to log attempts in the `cs329h` experiment. For basic authentication, set `MLFLOW_TRACKING_USERNAME` and `MLFLOW_TRACKING_PASSWORD`. Each tracked run writes its ID and UI link to `mlflow.json`. MLflow stores metrics, prompts and small logs. The local run directory holds the reward checkpoints and full predictions.

The dataset launchers upload each selected prompt under **Artifacts → prompts**. To attach the uploader to an active tracked run, use the training PID recorded in `status.json`.

```sh
.venv/bin/python scripts/upload-prompts.py outputs/YOUR-RUN --watch 10 --owner-pid PID
```

## vLLM benchmarks

On an idle GPU, compare Transformers and vLLM on distinct training histories from a saved run. The benchmark reports startup time, summaries per second and agreement between normalized summaries.

```sh
HF_HOME="$PWD/.cache/huggingface" HF_HUB_OFFLINE=1 \
  .venv/bin/python -m experiment.benchmark_generation --from-run outputs/YOUR-RUN \
  --output outputs/generation-benchmark --examples 32
```

For vLLM scheduler measurements, export the tokenized requests once and use the model snapshot path printed by the first command. Each case specifies submission size, maximum active sequences and batched-token budget, in that order.

```sh
.venv/bin/python scripts/prepare-vllm-benchmark.py --from-run outputs/YOUR-RUN \
  --output outputs/throughput-requests.json --examples 64
.venv-vllm/bin/python scripts/benchmark-small-vllm.py --model /path/to/snapshot \
  --requests outputs/throughput-requests.json --memory-fraction 0.45 \
  --cases 8:8:8192 64:8:8192 64:8:16384 --trials 3 --output outputs/throughput
```

## PRISM transfer to PersonalRewardBench

This optional evaluation uses each of 378 users' inner training preferences as history and scores 3,033 inner test pairs. Preparation checks the source run for overlapping targets. The paper's PRISM result uses the 1,000 released PLUS test pairs. [PersonalRewardBench paper](https://aclanthology.org/2025.acl-long.397/)

```sh
./scripts/score-personal-reward-bench.sh --run outputs/YOUR-COMPLETED-RUN \
  --output outputs/prism-transfer --prepare-only
./scripts/score-personal-reward-bench.sh --run outputs/YOUR-COMPLETED-RUN \
  --output outputs/prism-transfer --offline
```
