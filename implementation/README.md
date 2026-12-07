# PLUS + GEPA experiments

Run the commands below from `implementation/`. The project README gives the results and the CPU command to reproduce them. [Results, table and figures](../README.md#results)

## Training protocol

Each seed-42 run makes one shuffled pass over the released training rows in full 256-row rollouts. The reward model starts with a fresh reward head on the pretrained backbone and uses FP32 parameters with BF16 forward passes.

1. The frozen summarizer generates a preference summary for each user history with the incoming shared prompt.
2. GEPA uses the pre-update reward model to score the rollout's `reward_*` pairs, the same feedback PLUS uses for PPO. It screens proposals on three rows and selects the prompt with the highest rollout mean of `max(-10, log(sigmoid(chosen_reward - rejected_reward)))`. A batched evaluation can cross the 2,090-call stopping threshold.
3. The reward model takes one AdamW step on the same rows' `train_*` pairs using the incoming summaries. The winning prompt carries forward.

UF-P2, UF-P4 and PRISM ran for 39, 156 and 78 updates, respectively. After the last update, the final prompt and reward model scored the released `eval_*` pairs once. The dataset launchers set the summary task, decoding and training parameters. [UF-P2](scripts/run-gepa-uf-p2.sh) · [UF-P4](scripts/run-gepa-uf-p4.sh) · [PRISM](scripts/run-gepa-prism.sh)

## Train a new batch

Use Linux with uv, a BF16-capable NVIDIA GPU and a CUDA 12.8-compatible driver. The three reported runs took 34.6 hours total on one RTX 5090.

```sh
./scripts/setup-env.sh
./scripts/setup-vllm.sh
./scripts/download-data.sh
./scripts/download-models.sh
./scripts/run-final-results.sh --prepare --output outputs/final-results
./scripts/run-final-results.sh --execute outputs/final-results
```

Preparation saves the source snapshot, `plan.json` and `paper-runs.json` before training. Execution verifies completed runs and starts the remaining datasets. If training stops partway through a run, prepare a fresh batch in a new output directory.

## Verify a completed batch

With the local batch and downloaded PLUS data, refresh `results.json` and check the search logs, test scores and final checkpoint hashes on CPU.

```sh
./scripts/run-final-results.sh --report outputs/final-results
.venv/bin/python scripts/check-paper-runs.py --manifest outputs/final-results/paper-runs.json
```

To replay each final prediction on GPU, score the saved summaries with their original reward checkpoints.

```sh
./scripts/score-tests.sh --output outputs/final-results/replay \
  outputs/final-results/runs/*/attempt-001
```

## Tests

```sh
.venv/bin/python scripts/smoke.py
.venv/bin/python -m unittest discover -s tests
```

[Run diagnostics, MLflow and vLLM benchmarks](docs/run-reference.md) · [Legacy development experiments](docs/development.md) · [Upstream revisions](upstream-sources.json) · [PLUS license](plus/LICENSE) · [GEPA license](gepa/LICENSE)
