# Legacy development experiments

These UF-P2 experiments compare GEPA with a fixed prompt. GEPA selects prompts on a validation subset of the released training data. The paper's comparison with PPO uses each round's training rollout for selection. [Paper training protocol](../README.md#training-protocol)

Run the commands below from `implementation/` after setting up the training environment and downloading the data and models.

## Matched comparison

The default plan uses seed 42, 1,024 training rows, 256 validation rows, one warmup epoch and two update rounds. The fixed and GEPA runs share the starting prompt, reward-model initialization and training budget. The launcher checks fixed-run repeatability and reflection quality before starting the comparison.

```sh
./scripts/run-results.sh --plan-only --output outputs/uf-p2-dev
./scripts/run-results.sh --execute outputs/uf-p2-dev
```

Run `./scripts/check-results.sh outputs/uf-p2-dev --watch 10` in another terminal for progress. The batch writes per-seed accuracies and GEPA-minus-fixed differences to `results.json` and `results.csv`. When preparing a plan, use `--seeds 42 43 44` for matched seeds, `--prompt0 prompts/contrastive-v1.txt` for a shared custom prompt, or `--methods none fixed gepa` to include the no-summary control.

To score the final checkpoints from a completed matched comparison, pass both run directories explicitly.

```sh
./scripts/score-tests.sh --output outputs/uf-p2-dev/evaluation \
  outputs/uf-p2-dev/fixed-42 outputs/uf-p2-dev/gepa-42
```

For a single development run with a smaller budget, use the experiment launcher.

```sh
./scripts/run-experiment.sh --method gepa --train-limit 32 --validation-limit 8 \
  --rounds 1 --batch-size 8 --max-metric-calls 32
```

## Full-history runs

Start from a UF-P2 run with a saved `history-bundle.json` and chain-of-thought reflection. The launcher reuses its histories, starting prompt and seed, then trains fresh fixed and GEPA runs for ten rounds by default.

```sh
./scripts/run-full-history.sh --from-run outputs/YOUR-FULL-HISTORY-RUN \
  --output outputs/uf-p2-trajectory --plan-only
./scripts/run-full-history.sh --execute outputs/uf-p2-trajectory
./scripts/run-full-history.sh --report outputs/uf-p2-trajectory
```

The report exports completed rounds to `trajectory.json` and `trajectory.csv`.
