# CS329H

**[Read the preprint (PDF)](paper/pplus.pdf)** · Stanford CS329H course project

PPLUS replaces PPO fine-tuning of the PLUS preference summarizer with GEPA prompt optimization. A frozen Qwen2.5-3B-Instruct summarizes each user's past choices. A Qwen2.5-0.5B-Instruct reward model learns to rank responses using those summaries.

## Results

Each dataset has one PPLUS run (seed 42). We scored each released test pair once after the last update. Pairwise accuracy counts a win only when the chosen response scores higher than the rejected response. Ties count as errors.

| Dataset | Correct / test pairs | PPLUS | Published PLUS PPO | Difference (percentage points) |
| --- | ---: | ---: | ---: | ---: |
| UF-P2 | 1,404 / 2,000 | 70.20% | 69.40% | +0.80 |
| UF-P4 | 1,254 / 2,000 | 62.70% | 62.10% | +0.60 |
| PRISM | 642 / 1,000 | 64.20% | 62.9% | +1.30 |

For the 0.5B reward model, PLUS reports three-seed means for UltraFeedback in Table 1 and a point estimate for PRISM in Table 8. [PLUS paper](https://arxiv.org/html/2507.13579v4)

[Accuracy table](implementation/plots/paper-results/final-accuracy.csv) · [Per-pair rewards](implementation/plots/paper-results/test-rewards.csv) · [Per-round measurements](implementation/plots/paper-results/training-curves.csv) · [Final prompts and source hashes](implementation/plots/paper-results/sources.json)

## Reproduce the table and figures

Run from the repository root on Linux or macOS with uv installed. [Install uv](https://docs.astral.sh/uv/getting-started/installation/)

```sh
uv run implementation/plots/paper-figures.py reproduce
```

This recounts all 5,000 test pairs on CPU and writes Table 2 (CSV) and Figures 2 and 3 (PDF) to `implementation/outputs/paper-reproduction/`. [GPU training and checkpoint verification](implementation/README.md)
