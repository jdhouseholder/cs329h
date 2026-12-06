# CS329H

PPLUS tests whether prompt optimization can replace PPO fine-tuning of the preference summarizer in PLUS. GEPA revises a shared prompt for a frozen Qwen2.5-3B-Instruct model that summarizes each user's past choices. A Qwen2.5-0.5B-Instruct reward model learns to rank responses using those summaries.

## Results

The December 6 release reports the three seed-42 runs named in the batch plan before training. In each 256-row training rollout, GEPA selected the prompt on the `reward_*` pairs using the reward model before its update. The reward model then trained on the same rows’ `train_*` pairs.

After the last update in each run, we used the final prompt and reward model to score the released test rows’ `eval_*` pairs once. Pairwise accuracy counts a prediction as correct only when the chosen response receives a strictly higher reward. Ties count as errors.

| Dataset | Correct / test pairs | PPLUS | Published PLUS PPO | Difference (percentage points) |
| --- | ---: | ---: | ---: | ---: |
| UF-P2 | 1,404 / 2,000 | 70.20% | 69.40% | +0.80 |
| UF-P4 | 1,254 / 2,000 | 62.70% | 62.10% | +0.60 |
| PRISM | 642 / 1,000 | 64.20% | 62.9% | +1.30 |

The PPO column uses the published results for the 0.5B reward model. PLUS reports three-seed means for UltraFeedback in Table 1 and a point estimate for PRISM in Table 8. [PLUS paper](https://arxiv.org/html/2507.13579v4)

The release includes the scores for all 5,000 pairs, the per-round measurements, and the final guidance for each dataset. [Accuracy table](implementation/plots/paper-results/final-accuracy.csv) · [Per-pair rewards](implementation/plots/paper-results/test-rewards.csv) · [Training curves](implementation/plots/paper-results/training-curves.csv) · [Final prompts and source hashes](implementation/plots/paper-results/sources.json)

## Reproduce the table and figures

From the repository root on Linux or macOS, run the following command with uv installed. It recounts the saved rewards and renders Figures 2 and 3 on CPU. [Install uv](https://docs.astral.sh/uv/getting-started/installation/)

```sh
uv run implementation/plots/paper-figures.py reproduce
```

The command writes `final-accuracy.csv`, `training-curves.pdf`, and `search-diagnostics.pdf` to `implementation/outputs/paper-reproduction/`.

## Train a new batch

Training uses Linux, a BF16-capable NVIDIA GPU, and a CUDA 12.8-compatible driver. The three reported runs took 34.6 hours total on one RTX 5090. Run these commands from the repository root.

```sh
./implementation/scripts/setup-env.sh
./implementation/scripts/setup-vllm.sh
./implementation/scripts/download-data.sh
./implementation/scripts/download-models.sh
./implementation/scripts/run-final-results.sh --prepare --output outputs/final-results
./implementation/scripts/run-final-results.sh --execute outputs/final-results
```

The implementation guide covers the training recipe, checkpoint verification, and tests. The bundled PLUS and GEPA sources retain their upstream licenses. [Implementation guide](implementation/README.md) · [Upstream revisions](implementation/upstream-sources.json) · [PLUS license](implementation/plus/LICENSE) · [GEPA license](implementation/gepa/LICENSE)
