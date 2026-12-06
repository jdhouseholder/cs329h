# PLUS + GEPA experiments

## Reproduce the paper

Run this from the directory containing this README on Linux or macOS. uv sets up Python 3.12 and Matplotlib 3.11.2. The script then recounts 5,000 test pairs and renders both plots on CPU in a few seconds. [Install uv](https://docs.astral.sh/uv/getting-started/installation/)

```bash
uv run plots/paper-figures.py reproduce
```

Open `outputs/paper-reproduction/` for `final-accuracy.csv` (Table 2), `training-curves.pdf` (Figure 2), and `search-diagnostics.pdf` (Figure 3).

**Optional GPU training.** To run the current recipe on Linux, use a BF16-capable NVIDIA GPU with a CUDA 12.8-compatible driver. The three reported seed-42 runs took **34.6 hours total on one RTX 5090**.

```bash
./scripts/setup-env.sh && ./scripts/setup-vllm.sh
./scripts/download-data.sh && ./scripts/download-models.sh
./scripts/run-final-results.sh --prepare --output outputs/final-results
./scripts/run-final-results.sh --execute outputs/final-results
```

`experiment/` contains data loading, training, and evaluation. `scripts/` holds the launchers, `plots/` holds the released scores and plotting code, and `plus/` and `gepa/` contain the upstream implementations.

## Comparing GEPA with PPO in PLUS

We test whether GEPA can outperform PPO on PLUS's held-out preference-prediction task.

**PPO fine-tuning of the summarizer was unnecessary to reach PLUS's published
accuracy levels in these runs.** GEPA updated the text instructions given to
a frozen Qwen2.5-3B-Instruct summarizer. The Qwen2.5-0.5B-Instruct reward model
continued to learn from preference pairs. With seed 42, this procedure achieved
70.20% on UF-P2, 62.70% on UF-P4 and 64.20% on PRISM.

Accuracy is the fraction of pairs for which the reward model assigns the preferred response a strictly higher reward. Ties count
as errors. The comparison uses the Qwen-0.5B columns of Table 1 for UltraFeedback
and Table 8 for PRISM. [PLUS paper](https://arxiv.org/html/2507.13579v4)

| Dataset | Correct / total pairs | GEPA accuracy | Exact ties | Published PLUS PPO | GEPA − PLUS (pp) |
| --- | ---: | ---: | ---: | ---: | ---: |
| UF-P2 | 1,404 / 2,000 | 70.20% | 9 | 69.40% | +0.80 |
| UF-P4 | 1,254 / 2,000 | 62.70% | 4 | 62.10% | +0.60 |
| PRISM | 642 / 1,000 | 64.20% | 5 | 62.90% | +1.30 |

The numeric results include all 5,000 pairs of chosen and rejected rewards in
released row order. The source manifest includes the three final instructions,
their fixed summary-task versions, and hashes for the input files and final reward
parameters. [Row scores](plots/paper-results/test-rewards.csv) ·
[Results table](plots/paper-results/final-accuracy.csv) ·
[Per-round measurements](plots/paper-results/training-curves.csv) ·
[Final instructions and source hashes](plots/paper-results/sources.json)

The table and figures use the three runs in `outputs/final-seed-42-reviewed`,
completed December 6. Each used the reward tokenizer's default right padding
during search, RM training and evaluation. The release recounts strict wins from
the saved rewards and verifies each saved checkpoint against the parameter hash
recorded after its last update. A separate December 2 GPU replay documents the
earlier November experiments. [November checkpoint replay](reproducibility/paper-result-replay.json)

**Comparison with published PPO.** The three point differences give the scale of
performance achieved through prompt adaptation. Each dataset has one GEPA run.
PLUS reports
three-seed means with 95% t-intervals for UF-P2 (±2.81 pp) and UF-P4 (±0.69 pp).
Table 8 gives a point estimate for PRISM. The differences compare the two
training recipes, including our reward-head initialization, precision and update
schedule. GEPA's between-seed variation and uncertainty in the differences from PPO
remain unmeasured.

The authors also distribute example predictions. The two files labeled for
the matching Qwen 3B summarizer and 0.5B reward model contain 1,403/2,000
correct decisions on UF-P2 (70.15%) and 1,244/2,000 on UF-P4 (62.20%). Against
those individual exports, GEPA scored +0.05 pp on UF-P2 and +0.50 pp on UF-P4.
The files omit seed and row identifiers. The PRISM example is labeled for a
3B reward model. The primary table above uses the published PLUS values throughout.
[Authors' data release](https://github.com/nam630/pluralistic_user_summary_public/blob/4f0e7f9103422b3b45845e7f170c546504c2e269/README.md#L94) ·
[Recount from examples.zip](scripts/check-plus-examples.py)

**Integration.** Each round started with 256 training rows and their incoming-prompt
summaries. GEPA scored candidate instructions on the rollout's `reward_*` pairs
with the pre-update reward model. Selection maximized the rollout mean of
`max(-10, log(sigmoid(chosen_reward - rejected_reward)))`. The reward model then
took one optimizer step on the same rows' `train_*` pairs with the incoming
summaries. The winning instruction carried forward. All 273 rounds fully evaluated
eight candidates including the incumbent. After the final update, we measured
pairwise accuracy with the selected instruction. Paper-run preparation and results
collection verify the data hashes.
A CPU replay of the saved logs verified all 593,034 search scores, reconstructed
the inputs to all 7,217 reflections, and recovered the selected guidance in every round.
The selected guidance improved the rollout objective in 236 of the 273 rounds.
[Run paths and hashes](plots/paper-results/sources.json) ·
[Run the verifier](scripts/check-paper-runs.py)

| Dataset | Rounds | Row-level search scores, including screens | Summary tokens generated during search | Reflection tokens generated during search |
| --- | ---: | ---: | ---: | ---: |
| UF-P2 | 39 | 85,101 | 2,207,874 | 1,449,811 |
| UF-P4 | 156 | 339,234 | 8,519,446 | 5,757,152 |
| PRISM | 78 | 168,699 | 7,115,070 | 2,448,489 |

Token counts sum `generated_tokens` for fresh `summary` and `reflection`
records in the `search` phase of each reported run. They include unsuccessful
proposal attempts. Rollout generation, reward-model training and final evaluation
are additional work.

**What varied by user.** On UF-P2 and UF-P4, 99.5% and 99.3% of untied predictions
agreed with the model's most frequent choice for the same prompt and response
pair across histories. Assigning that choice to every row for the pair gives
70.50% and 62.85% in a post-hoc diagnostic using the saved predictions. Thus the
benchmark accuracies give little evidence of user-specific decisions on UF.
PRISM has a different target pair on every evaluation row, so this diagnostic applies
only to UF. All three final instructions themselves name a preference for detailed
explanations. [Final instructions](plots/paper-results/sources.json) ·
[Row scores](plots/paper-results/test-rewards.csv)

**Reflection parsing.** Of 7,217 reflection attempts, 4,093 produced candidate
instructions for the three-row screen. GEPA fully evaluated a revision when
its mean score on those rows exceeded the parent's. The final UF-P2 guidance
distinguishes users who prefer detail from those who prefer brevity. UF-P4
repeatedly assumes a preference for detail. PRISM emphasizes actionable steps
and empathy and introduces logotherapy. [Final instructions](plots/paper-results/sources.json)

**Summary decoding.** The reported runs followed the released PLUS actor and
used EOS as the final token when a summary reached its 256-token cap.
Thirteen rollout summaries and 66 fresh search summaries reached the cap.
All 5,000 final test summaries ended before the cap.

The pre-analysis plan proposed three to five seeds and a probability objective.
The reported experiments used one seed, the clipped log-probability objective,
and a fresh GEPA search initialized with the preceding winner each round.
Reflection used the frozen model and structured reward-model feedback. The
reported endpoint is reward-model pairwise accuracy.

## Paper figures

`plots/paper-figures.py` also renders the paper figures from the saved runs using CPU
plotting. For a completed run it checks the training accuracy and loss against
the optimizer events, the search metrics against the saved GEPA rounds, and the
test accuracy against the row-level rewards. The default manifest is
`outputs/final-seed-42-reviewed/paper-runs.json`. Its three run directories
were specified before training. The numeric release records the manifest hash.
[Source manifest](plots/paper-results/sources.json)

From `implementation/` with the reviewed batch directory available, the
following commands reproduce the numeric release and figures.

```bash
# Verify the final checkpoints on CPU and export the paper data.
.venv/bin/python scripts/plot-paper.py --release plots/paper-results

# Preview a manifest containing an in-progress run.
uv run --no-project --python .venv/bin/python --with matplotlib==3.11.2 \
  python plots/paper-figures.py --manifest outputs/YOUR-BATCH/paper-runs.json --preview

# Export after every run in the prepared manifest has completed its final evaluation.
uv run --no-project --python .venv/bin/python --with matplotlib==3.11.2 \
  python plots/paper-figures.py
```

The temporary plotting environment leaves the experiment environment intact.
Final exports go to `outputs/paper-figures/`; previews go to its `preview/`
subdirectory, carry a preview label, and shade unobserved rounds. Each export
includes PDF, SVG and 300-DPI PNG figures, CSV data, captions, input snapshots,
and source hashes. The default width is 5.5 inches, matching the NeurIPS template.
Use `--output`, `--width`, `--formats`, or `--window` to customize the export.
To reproduce a previous export after its source logs have changed, pass
`--snapshot outputs/paper-figures/preview/input-snapshot.json` with the same
plotting options (and `--preview` if the snapshot contains incomplete runs).

The manuscript typesets the system diagram (Figure 1) and prompt pairs (Figures 4–6) directly in LaTeX.

- **`training-curves` (Figure 2)** shows one column per dataset with RM training
  accuracy, RM pairwise loss, and the selected prompt's objective gain over the
  incoming prompt. RM curves use `train_*` pairs before each optimizer step;
  prompt gains use `reward_*` pairs scored by the same pre-update RM within each
  round. Faint lines show raw values and solid lines show a five-round trailing
  mean, using the available prefix at the start. `--window 1` shows raw curves.
- **`final-accuracy.csv` (Table 2)** compares final test pairwise accuracy with the published PLUS values.
- **`search-diagnostics` (Figure 3)** shows each prompt's log-probability objective and
  reward-pair accuracy, plus the change in accuracy from the incoming prompt to the selected prompt.
  The incoming prompt is the prompt carried into that round. Selection maximizes the
  log-probability objective, so accuracy can decrease within a round.

## Final results batch

The final batch runs **one GEPA experiment per dataset**, each with seed 42,
sequentially in the order UF-P2, PRISM, UF-P4. It uses PLUS's released summary
decoding and the established reward-head initialization. All three share the GEPA recipe:
the same objective, decoding, RM schedule, and built-in reflection templates.
Each round has a 2,090-row search budget. This covers the incumbent and seven
challengers when each three-row screen succeeds. Failed screens also use the
budget. Each dataset supplies its released histories, seed guidance
adapted from its PLUS prompt, and summary word limit (50 words for UF, 100 for
PRISM). Our fixed task places the editable guidance before the request for a
summary and explicitly tells the summarizer to leave historical requests unanswered.

The batch plan fixed the run for each dataset, its seed, and the search and optimizer settings before training. Each round, GEPA ranked prompts on the 256 training rollout rows using the pre-update RM and the same `reward_*` pairs that PLUS uses for PPO. The RM then trained on the rollout’s `train_*` pairs. After the last update, each run scored the released test rows’ `eval_*` pairs once with the final prompt and RM.

The three runs completed in `outputs/final-seed-42-reviewed` on December 6. The release manifest identifies their final prompts, predictions, and checkpoints. [Run manifest and hashes](plots/paper-results/sources.json)

```bash
# Refresh results.json from saved artifacts without GPU inference.
./implementation/scripts/run-final-results.sh --report outputs/final-seed-42-reviewed

# To train a new batch, prepare its plan and then execute it.
./implementation/scripts/run-final-results.sh --prepare --output outputs/final-results
./implementation/scripts/run-final-results.sh --execute outputs/final-results
```

Run these commands from the project root. The launcher resolves output paths
relative to `implementation/`. Each dataset has its own run.
The runner verifies and reuses completed runs, starts unstarted runs, and stops
at any incomplete or invalid attempt. Failed runs require a fresh launch in a
new output directory. Changed execution inputs require a newly prepared plan.
Immediately before starting each attempt, the runner checks native BF16 support
and vLLM's free-memory requirement on the visible GPU. If that check fails, the
attempt stays unstarted and the same plan can be executed again. Later model
loads and training allocations still depend on the memory available at that time.
`results.json` reports correct pairs, total pairs, final accuracy with a 95% Wilson
interval, and the percentage-point difference from PLUS's references: UF-P2
69.4 ± 2.81 and UF-P4 62.1 ± 0.69 (Table 1, mean and 95% interval over three seeds)
and PRISM 62.9 (Table 8). The GEPA Wilson intervals assume independent observations
and condition on the fitted model. In UF, multiple histories share a target pair.
Collection validates saved artifacts, including
rollout selection, final evaluation, the complete seeded rollout
schedule, and one RM update per round.
`score-tests.sh` separately verifies every prediction using the saved
checkpoint and exact final summaries, with no new summary generation
([Score saved checkpoints](#score-saved-checkpoints)).

Preparation writes the executable source to `source.zip` and pins its SHA-256 in `plan.json`. The prepared batch also contains `paper-runs.json`, which names its three attempts. When releasing a new batch, use `.venv/bin/python` from `implementation/` and pass the prepared manifest to `scripts/check-paper-runs.py --manifest` and `scripts/plot-paper.py --manifest`. Both tools load the final reward checkpoints on CPU for a prepared batch. The tracked November manifest selects the historical fallback.

The reviewed runs applied the released native BF16 pairwise arithmetic to the head outputs in both training and GEPA search. Each rollout reward was the negative pairwise loss, converted to float and clipped at −10. The November runs used FP32 for RM loss and Python double precision for search.

Every new run saves `recipe.json`, including implicit decoding/head choices,
and records `execution-inputs.json` before model startup. The search adapter
checks each candidate and its reflection feedback against the current training
rollout's row IDs and `reward_*` pairs before calling the model. The RM
update uses the summaries generated before search. If a committed instruction
cannot summarize a later rollout, the run fails explicitly at that rollout.
Worker communication errors
terminate the worker and run, so delayed replies cannot become another request's
summary. The run stops on failure.

Fresh training starts from the pinned pretrained Qwen backbone with a newly
initialized reward head, an empty AdamW state, and optimizer step zero. It does
not initialize the language-model backbone randomly. Existing output directories
and training resumes are rejected. Fresh reward training also rejects recognized
reward, critic, and sequence-classification checkpoints: resetting their head
would otherwise retain a previously trained backbone. Explicit checkpoint loading
for evaluation preserves the saved head. Arbitrary custom causal-LM directories
still require provenance checks; their architecture alone cannot prove their
training history.

New training runs generate summaries for each request. They do not import summaries from other runs or memoize generated text by history and instruction. The incoming rollout remains a single observation for the seed candidate and the RM update. Final checkpoint verification scores the summaries actually observed at final evaluation.

The earlier November UF-P2 run imported 256 training summaries. Their original records are retained in `summary-cache-inputs/`. UF-P4 and PRISM started with empty caches. All three November runs reused summaries within the run.

The comparison follows the agreed PLUS data and evaluation protocol, with GEPA
replacing PPO. It is not a numerically identical reproduction of the released
trainer. The established recipe explicitly initializes the reward head with
standard deviation `1/(hidden_size+1)`, stores RM parameters in FP32 with BF16 CUDA
forwards, and performs one optimizer step per 256-row rollout. The released PPO
entry point instead leaves the reward head to the model's missing-head
initialization; its documented command uses BF16 parameters and a 128-row training
batch. These implementation choices are recorded in the run recipe and training
plan and remain unchanged by the fresh-start audit.

```bash
# Run from the repository root with the local model caches and seed 42.
./implementation/scripts/run-gepa-uf-p2.sh   # writes outputs/uf-p2-gepa-plus-paper-42-UTCTIME

# Inspect the released data and resolved configuration without loading weights.
./implementation/scripts/run-gepa-uf-p2.sh --prepare-only \
  --output outputs/YOUR-PREFLIGHT
```

| Setting | Current protocol |
| --- | --- |
| Dataset | 10,000 UF-P2 training rows |
| Histories | The original four preference pairs per row; no expansion or filtering |
| Selection | Each round's 256 training rollout rows, scored on `reward_*` by the pre-update RM |
| Reporting | Pairwise accuracy over 2,000 `eval_*` comparisons after the final round |
| Summarizer / RM | Frozen Qwen2.5-3B-Instruct / trainable Qwen2.5-0.5B-Instruct |
| Training | One shuffled episode, 256-row rollouts, `drop_last=True`: 39 rounds, 9,984 pair exposures, 16 dropped rows |
| RM warmup | None; each rollout is followed by one RM optimizer update |
| RM summaries | Generated before the prompt update, matching the authors' rollout timing |
| RM optimizer | AdamW, LR 9e-6, betas (0.9, 0.95), no weight decay, clip 1.0; 3% LR warmup, cosine decay to 10% |
| Summary format | One user message containing the released history, editable extraction guidance, and a fixed summary task requesting `##Summary` and under 50 words; no hard word trimming |
| GEPA search | Preference log-probability objective; CoT reflection, 2,090 metric-call threshold per rollout; no separate proposal-attempt cutoff; three reflection examples, 2,048 output tokens |
| Generation | vLLM samples each requested summary with temperature 1.0, top-p 1.0, top-k disabled and a 256-token cap. Identical tokenized prompts have the same sampling seed. |

The UF-P2 launcher shares PRISM's models, optimizer, search objective, reflection
settings. Current summary decoding follows PLUS's released defaults; historical runs retain their original decoding. Dataset-specific
settings follow PLUS: UF-P2 requests under 50 words, while PRISM requests under
100 words. Every dataset gets the same search budget per round: 2,090 calls,
`8 * 256 + 7 * (2 * 3)`, for the incumbent plus seven challengers on the 256-row
rollout. Failed screens consume calls and a completed batch can overshoot the
threshold. The number of fully evaluated challengers is recorded for each round.
Test accuracy is reported on `eval_*`; GEPA selection and reflection feedback use
the training rows' `reward_*` pairs, and RM updates use `train_*`. In PRISM's test
rows, `reward_*` and `eval_*` coincide. New `plus-paper` CLI runs default to
`--evaluation-pair eval` and `--selection-source rollout`; executing
paper runs with other selection or target settings is rejected before model
startup. Saved paper configurations require explicit rollout selection metadata.

In paper runs, `split.json` records the final evaluation row IDs under the historical field name `validation_ids`. GEPA receives the current training rollout as both its `trainset` and `valset`.
`rm-training.json` records every rollout, the dropped rows, and optimizer budget.
Under rollout selection, test accuracy is computed once, after the final round: it
is saved as that round's `evaluation-N.json`, in the last round of `metrics.json`,
and as `test-predictions.json`. Search objective, preference probability,
and preference accuracy are reported separately. Within each round, the seed
candidate and the RM update use the incoming summaries. A new training run
generates its own rollout summaries.

The default search objective is `log_probability`, matching the PRISM
run. GEPA maximizes the mean of `max(-10, log(sigmoid(r_chosen - r_rejected)))`;
the -10 floor matches PRISM's search reward. Empty PLUS summaries receive ordinary
RM scores, including the summary-conditioning prefix. The development protocol
retains its -11 penalty for invalid summaries. Accuracy remains the fraction with `r_chosen > r_rejected`.
Reports retain ordinary probability, unclipped log-probability, and the search
objective as separate fields. This default applies to every dataset, the single-run
and batch launchers, and new full-history trajectories. `--search-objective probability`
is available to reproduce legacy experiments. Saved plans/checkpoints without an
objective retain their historical probability objective when inspected; existing
results and running processes are not converted or rerun by this code change.

### UF-P4 with sampled decoding and log-probability search

```bash
./implementation/scripts/run-gepa-uf-p4.sh
# Data/configuration preflight without model loading:
./implementation/scripts/run-gepa-uf-p4.sh --prepare-only --output /tmp/uf-p4-preflight
```

This launcher uses seed 42, under-50-word summaries, log-probability as the GEPA
objective, and sampled summary and reflection decoding at temperature 1.0,
top-p 1.0 and top-k disabled. It uses the same 2,090-call search allowance on each
256-row rollout as UF-P2 and PRISM, with no separate proposal-attempt cap. Existing
final-results plans deliberately reject changed launcher files. Reflection uses the same
built-in meta-prompt and system prompt as UF-P2 and PRISM.
One episode over UF-P4's 40,000 training rows gives 156 rounds,
39,936 training-pair exposures and 64 dropped rows.

The final batch starts UF-P4 from the base reward model.

The UF-P4 launcher uses `--evaluation-pair eval` for reported accuracy.
GEPA scores the training rollout's `reward_*` pairs for selection and reflection.
The RM trains on `train_*` pairs. Predictions and aggregate evaluations record
the pair type in `scored_pair`.

New `plus-paper` runs use the released code's summary sampling defaults:
`do_sample=True`, temperature 1.0, top-p 1.0, with top-k filtering disabled,
at least one generated token, and only the tokenizer EOS as the stop token.
The repetition penalty comes from the pinned model's generation configuration
(1.05 for Qwen2.5-3B-Instruct). Both backends record the resolved settings;
vLLM uses a run-local generation configuration to prevent additional model EOS
IDs from being merged into summary requests. Both backends implement the PLUS
actor's final-token replacement on capped summaries. The saved configuration
identifies the decoding used for each run. Reflection decoding is separate.
These values come from the authors' [training entry point](https://github.com/nam630/pluralistic_user_summary_public/blob/main/openrlhf/cli/train_ppo.py)
and `Actor.generate`; the paper's hyperparameter table does not specify decoding.
Both vLLM and Transformers accept `--summary-temperature`, `--summary-top-p`,
and `--summary-top-k`. `--summary-temperature 0` explicitly selects greedy decoding.
New GEPA runs also sample reflection at temperature 1.0, top-p 1.0, with top-k
disabled, using its separate 2,048-token budget. `--reflection-temperature`,
`--reflection-top-p`, and `--reflection-top-k` control it independently of summaries.
Each reflection attempt receives a fresh reproducible seed derived from the search
seed, attempt number, and prompt. Repeated feedback can therefore yield different
proposals. Reflection remains on the local Qwen2.5-3B model.
Saved configurations without sampling fields retain their original greedy decoding.

Each summary request uses the configured seed and tokenized prompt. Repeated requests generate a fresh result and can produce the same text. The generation log records each draw. In earlier vLLM repeatability checks, the same code, prompt and settings reproduced 128 of 209 and 144 of 256 summary texts.

The UF-P2 full-data launcher selects `summary_task_version: fixed-v1`,
requesting under 50 words in both the summary task and reflection meta-prompt,
matching PLUS's UltraFeedback prompt. The earlier 100-word variant remains
available through `--summary-task-version fixed-100-v1`.
The base `plus-paper` CLI default is also `fixed-v1` (under 50 words), except that
PRISM defaults to `fixed-prism-v1` ([PRISM](#prism)). GEPA edits only
the preference-extraction guidance; the application always appends the request
to summarize historical preferences, avoid answering historical questions, stay
under the selected word limit, and start with `##Summary`. The default seed guidance retains
the original instruction to compare the user's chosen and rejected responses.
`summary-contract.txt` records the fixed prompt, including in preparation-only
runs. `--summary-task-version legacy` retains the former fully editable prompt;
saved model configurations without a version also replay that former behavior.
Compliance logs use the selected limit; generated PLUS summaries are not hard-trimmed.

Reflection uses a task-specific meta-prompt to revise the current extraction
instructions, starting from `prompt0`. It asks for reusable extraction strategies
grounded in each user's chosen/rejected contrasts, with an explanation of how each
revision addresses an observed summary success or failure. Preference dimensions
such as detail, tone, and confidence depend on each user's history. Example topics,
answers, and formatting requirements must not become shared instructions. The
feedback field `correct` describes the reward model's ranking, not factual correctness.
Historical chosen/rejected responses are distinguished from generated summaries,
which users have not judged. A worked example shows how opposite historical choices
can support opposite preferences for brevity or explanation. Reflection prioritizes
evidence for preference tradeoffs over summary tone or layout, considers alternative
explanations, and preserves ambiguity when histories provide the same evidence.
The exact meta-prompt is saved as `reflection-template.txt`; running processes keep
their already-loaded template. Reflection requests reasoning followed by a final
policy. Instructions may vary in length and structure and include examples that
demonstrate the extraction method. There is no short-command
limit, persona-pattern filter, or eight-word overlap veto. New paper runs take
a fenced policy immediately after the final label or a single fence enclosing
the entire response. A labelled prose policy is also accepted on EOS. The
parser skips competing final sections and embedded examples with ambiguous
boundaries. A longer outer fence lets the policy include its own fenced examples.
GEPA scores the extracted text.
Each proposal reflects on three examples from the current rollout and must improve
their summed score to reach the full 256-row rollout evaluation. The 2,090-call
threshold is equivalent to the incumbent plus seven challengers when every proposal
passes its screen: `8 * 256 + 7 * (2 * 3)`. Failed or malformed attempts consume metric calls too,
so the budget is not a guaranteed number of full evaluations. A completed batch
can overshoot the threshold. Rejected attempts continue until the metric budget
is spent; `--max-proposals 0` disables the optional extra attempt limit by default.
Saved explicit limits and already-running processes retain their settings.
Search metrics distinguish proposal attempts, fully evaluated challengers, and
the stopping reason. Override `--max-metric-calls` to change the budget.
A reflection whose three examples exceed the
input budget is skipped and counted as an invalid proposal (`input_too_long`);
summary and reward-model inputs over budget remain fatal. Nothing is truncated.
New summary generation records include `compliance`: marker presence, whether
the output starts with the marker, summary word count, whether it is under the
selected word limit (for example, at most 49 words for UF's 50-word task, excluding
the marker), EOS completion, and token-cap status.
These measurements also appear as `summary.compliance` events. They do not
reject or truncate otherwise nonempty outputs. The 256-token generation budget
is unchanged. New paper runs decode the complete prompt and generated tokens, then apply the released PLUS last-marker extraction.

The reference is the [PLUS paper](https://arxiv.org/html/2507.13579v4) and
[released training code](https://github.com/nam630/pluralistic_user_summary_public).
This is a GEPA adaptation under that data and batch protocol, not an exact PPO
reproduction: prompt optimization replaces PPO adaptation,
and single-device FP32 RM parameters with BF16 forward passes replace DeepSpeed
BF16 storage. GEPA selects on training rollouts. Final scoring follows PLUS's
`eval_ppo` step. Like PLUS, this implementation scores whatever text
follows `##Summary`, including an empty string, with the summary prefix intact.
The no-summary baseline omits that prefix explicitly.
RM updates take one AdamW step over each 256-pair rollout (39, 78 and 156 steps
for UF-P2, PRISM and UF-P4), following Table 13's RM batch size of 256. Under PLUS's
released code, the README launch command (`--train_batch_size 128`, with a 1.5B RM)
and Table 13's micro batch size of 2 would each take two optimizer steps per rollout.
The PRISM and UF launchers retain explicit RM value-head reinitialization with
`init_value_head=True` (std about 0.00112).
PLUS's documented `train_ppo` entry point uses HF's default head initialization
(std 0.02), while its alternate `train_ppo_rm` entry point requests reinitialization.
These shared implementation choices have unmeasured effects; matching the
PRISM recipe does not imply exact parity with every PLUS implementation detail.

## PRISM

The paper reports the PRISM run in `outputs/final-seed-42-reviewed`.

```bash
# Run from the repository root. The launcher writes outputs/prism-gepa-logp-3b-42-UTCTIME.
./implementation/scripts/run-gepa-prism.sh

# Inspect the data and resolved configuration without loading weights.
./implementation/scripts/run-gepa-prism.sh --prepare-only --output outputs/YOUR-PREFLIGHT
```

| Setting | PRISM |
| --- | --- |
| Dataset | 20,000 training rows with three historical pairs each |
| Training | One shuffled episode of 256-row rollouts: 78 rounds, 19,968 pair exposures, 32 dropped rows |
| Summary task | `fixed-prism-v1`: under 100 words, as PRISM's released prompt requests; seed guidance from that prompt (verbosity, diversity, fluency) |
| GEPA budget | 2,090 metric calls per 256-row training rollout (`8 * 256 + 7 * (2 * 3)`) |
| Everything else | The current protocol above: models, RM optimizer, sampling, objective, reflection |

`fixed-prism-v1` is the default summary task for `--dataset prism` under
`plus-paper` and is rejected for other datasets. The launcher uses `eval_*` for
the final evaluation. On PRISM the two target types agree for these comparisons.
`tests/test_prism_protocol.py` verifies the prompt texts against their recorded
hashes. Seeded vLLM sampling is not
bit-reproducible, so exact summary texts will differ between runs.

## Legacy development commands

The commands and budgets in this section reproduce older development runs.
Use `run-gepa-uf-p2.sh` above for the current protocol. Saved plans keep
their existing configurations.

Run these commands from the repository root.

| Command | Purpose |
| --- | --- |
| `./implementation/scripts/run-full-history.sh` | Longer matched CoT + full-history trajectory: one seed, 10 rounds by default |
| `./implementation/scripts/run-results.sh` | Matched fixed + CoT GEPA comparison, with repeatability and CoT quality gates |
| `./implementation/scripts/run-experiment.sh --method fixed` | One fixed run; use `--method gepa` or `--method none` for the other methods |

To reproduce an older development trajectory, reuse the saved inputs of a full-history run,
including a failed run. This preserves its data, history/context budgets,
starting instruction, and models. It starts both methods from their original
RM initialization, with one optimizer/LR schedule covering the entire longer
run. Ten rounds is a development budget, not a convergence claim.

```bash
# Audit and save a new plan without loading model weights.
./implementation/scripts/run-full-history.sh \
  --from-run outputs/uf-p2-expanded-history-next/gepa-42 \
  --output outputs/YOUR-TRAJECTORY --plan-only

# Execute the saved plan. Incomplete runs stop execution.
./implementation/scripts/run-full-history.sh --execute outputs/YOUR-TRAJECTORY
./implementation/scripts/check-results.sh outputs/YOUR-TRAJECTORY --watch 10
```

The default is fixed and GEPA on the **same full histories**, with one matched
seed inherited from the source run, one warmup phase, and 10 update rounds.
For the current 1,024-row, batch-128, one-epoch configuration this is 88 RM
optimizer steps per method. Use `--rounds`, `--epochs`, `--seed`, or
`--max-metric-calls` when creating a new plan to change those budgets. Executing
a saved plan reuses verified completed methods and starts unstarted methods.
An incomplete method stops execution; launch a fresh trajectory in a new output
directory to retry. The source run is preserved.

This trajectory launcher checks the saved history fingerprints and current
data before model loading, and validates completed runs using the usual batch
checks. It does not run the separate small-model repeatability/CoT gates.
Each child saves per-round metrics and instructions; `trajectory.json` and
`trajectory.csv` export completed rounds after completion or failure. Refresh
those exports during a run with:

```bash
./implementation/scripts/run-full-history.sh --report outputs/YOUR-TRAJECTORY
```

`run-results.sh` and `run-experiment.sh` use the defaults below. These general launchers use
released histories unless a prepared history bundle is supplied to the
single-run command with `--history-bundle`.

| Setting | Default |
| --- | --- |
| Dataset | UF-P2 |
| Training / validation rows | 1,024 / 256 |
| Training seed / split seed | 42 / 42 |
| Summarizer and reflector | Frozen Qwen2.5-3B-Instruct. Both launchers generate summaries greedily. GEPA reflection is greedy in `run-results.sh` and uses temperature 1.0 in `run-experiment.sh`. |
| Reward model | Trainable Qwen2.5-0.5B-Instruct |
| Initial instruction | Original PLUS prompt |
| RM schedule | One warmup epoch, then two rounds with one RM epoch each |
| RM optimizer | AdamW, LR 9e-6, betas (0.9, 0.95), no weight decay, gradient clip 1.0 |
| Effective RM batch | 128 pairs; 24 optimizer steps across the three passes |
| LR schedule | 3% warmup, then cosine decay to 10% of the initial LR |
| GEPA budget | 2,048 metric calls per round; actual calls may exceed the threshold by an evaluation batch |
| Reflection | CoT, 2,048 output tokens, one training example per proposal |
| Evaluation | Development validation |

Preview a comparison without loading models:

```bash
./implementation/scripts/run-results.sh --plan-only
```

Start the comparison and monitor it from another terminal:

```bash
./implementation/scripts/run-results.sh
./implementation/scripts/check-results.sh --watch 10
```

The comparison first runs two identical fixed checks and one CoT GEPA check
on 256 training / 8 validation rows, with one round and 32 metric calls.
The training size ensures the PLUS scheduler advances beyond its initial
zero-LR step. Measurements start only after repeatability and reflection-quality
checks pass. The CoT gate requires real EOS-terminated, uncapped reflections,
at least one valid proposal, at most 10% malformed proposals, no summary
rejections, and the requested distinct feedback rows for larger minibatches.

Use flags on the same command for controlled changes:

```bash
# Three matched seeds, on the same split and selected rows.
./implementation/scripts/run-results.sh --seeds 42 43 44

# Start both methods from the same snapshotted custom instruction.
./implementation/scripts/run-results.sh --prompt0 prompts/contrastive-v1.txt

# Change only the number of examples per reflection.
./implementation/scripts/run-results.sh --reflection-minibatch-size 2

# Include the optional no-summary control.
./implementation/scripts/run-results.sh --methods none fixed gepa
```

Paths passed to scripts are resolved from `implementation/`; absolute paths
also work. Use `--output outputs/DESCRIPTIVE-NAME` to name a new comparison.
This small development run uses 32 training rows and eight validation rows drawn from the released training split.

```bash
./implementation/scripts/run-experiment.sh --method gepa \
  --train-limit 32 --validation-limit 8 --rounds 1 \
  --batch-size 8 --max-metric-calls 32
```

The single-run command supports `--prepare-only` for data auditing without
models and `--train-limit 0 --validation-limit 0` for all eligible rows.
Matched batches require positive row limits. Use `--help` on either launcher
for the available settings.

The former `run-baseline-gepa.sh`, `run-rm-baseline.sh`, `run-cot.sh`, and
`run-prompt0.sh` wrappers have been consolidated into these two commands.
Custom-prompt comparisons use the same RM recipe as original-prompt comparisons.
Test scoring is a separate explicit step.

## Outputs

Training runs start from the configured base models and save the final reward
model after the last round. Training-state checkpoints and resume commands have
been removed. If training is interrupted, start a new run in a new output directory.

Runs record their execution inputs before model startup, save per-round prompts
and metrics, and write JSON artifacts atomically. Final model exports, predictions,
and provenance remain available for result verification.

Comparisons create `outputs/uf-p2-results-TIMESTAMP/` unless `--output` is set:

```text
plan.json                 resolved settings for every child run
batch-status.json         current batch state and active child
prompt0.txt               custom prompt snapshot, when supplied
gate-fixed-a/             first fixed repeatability check
gate-fixed-b/             second fixed repeatability check
gate-gepa/                CoT quality check
fixed-42/                 fixed measurement
gepa-42/                  GEPA measurement
results.json, results.csv matched development results
```

Each child saves its config, data audit/split, source hashes, initial and final
instructions, predictions, metrics, and final reward-model checkpoint.
`rm-training.json` records the optimizer recipe and planned training exposure.
`run.log`, `events.jsonl`, and `status.json` track progress; `stacks.log` records
stack traces after a minute without an event. `search-N.json` separates
frozen-RM prompt-search scores from post-training validation scores.

New runs also flush `generations.jsonl` after every generated summary or reflection,
so text can be inspected during warmup and retained after a failure. Records have
`schema_version: 1`, a timestamp, phase, and a zero-based round (`null` during
warmup). The `kind` field distinguishes:

- `summary`: raw output, normalized summary, normalization changes, validity,
  token counts, EOS/cap flags, duration, and the extraction instruction.
- `summary_use`: the summary used for an example, with `cached` distinguishing
  reuse from a new generation.
- `evaluation`: fresh chosen/rejected rewards, margin, probability, and accuracy.
- `reflection_feedback`: the instruction and training example IDs supplied to
  the next reflection.
- `reflection`: full input messages and raw response, extracted final policy,
  token counts, and parse/rejection information, including capped outputs.

Summary generation, use, and evaluation records share `summary_key`,
`example_id`, `instruction_sha256`, and `history_sha256` where applicable. The key
depends on history and instruction, so cache reuse across example IDs remains
traceable. Full summary histories are referenced by example ID and a hash of
their JSON messages; reconstruct them from the saved split, source data, and
`history-bundle.json` when present. They are not repeated in every record.
These local records are excluded from MLflow artifact uploads. Existing running
processes acquire this logging only on their next launch; older runs cannot
recover unlogged text from progress metrics alone.

The archived `summary-cache.json` files document which training summaries older runs imported. New runs generate fresh summaries throughout warmup, search and final scoring.

Execute a saved comparison plan:

```bash
./implementation/scripts/run-results.sh --execute outputs/YOUR-BATCH
./implementation/scripts/check-results.sh outputs/YOUR-BATCH --watch 10
```

Execution validates and reuses completed runs and starts unstarted runs. It stops
on an incomplete run without moving its artifacts or launching a retry. Historical
direct/no-CoT results remain readable; unfinished legacy no-CoT plans are rejected.
A fresh comparison needs a new output directory. Custom prompts are copied into
the batch so later source edits cannot change the saved condition.

The report shows per-seed accuracy and GEPA-minus-fixed percentage points.
A single-seed comparison reports no sample standard deviation. Use matched
seeds 42, 43, and 44 for the larger comparison; validation rows are shared
across seeds, so their counts must not be pooled as independent observations.

## MLflow tracking

Training runs, checkpoint evaluations, and crossover analyses use the
single **`cs329h`** MLflow experiment. To enable tracking, set
`MLFLOW_TRACKING_URI` to your server's URI. For servers that use basic
authentication, set `MLFLOW_TRACKING_USERNAME` and `MLFLOW_TRACKING_PASSWORD`
in the environment. The setup script installs the pinned `mlflow-skinny` client.

Every training attempt gets its own run, named `OUTPUT-NAME-UTCTIME-RANDOM` so
retries and reruns of one condition are distinguishable; the suffix is also the
`run_uid` tag and is saved with `run_name` in `mlflow.json`. Runs are tagged by batch, method, seed,
dataset, history mode, and gate/measurement stage. All methods log optimizer-step
loss, accuracy, and learning rate; per-phase RM metrics and post-training
validation scores are separate from frozen-RM GEPA search scores. New checkpoint
evaluations have `kind=checkpoint_evaluation` and link to their source training run when
it was tracked. Crossover analyses have `kind=crossover`. These all share the
same experiment; `MLFLOW_EXPERIMENT_NAME` and `MLFLOW_EXPERIMENT_ID` do not change
the project's destination.

Each output directory records its run ID and UI link in `mlflow.json`. Small
configuration, provenance, result, prompt, and log files are uploaded when an
attempt ends, including failed attempts. Artifacts are limited to 5 MiB per
file and 20 MiB total; skipped files are listed in `mlflow.json`. Checkpoints,
prediction dumps, raw history bundles, caches, and GEPA state remain local.

`run-gepa-uf-p2.sh` also starts a lightweight prompt uploader. As soon as
each GEPA search commits its selection, MLflow **Artifacts → prompts** contains
`latest.txt`, `latest.json` (round and search scores), and `round-001.txt`,
`round-002.txt`, etc. These artifact round numbers start at one; the original
local `instruction-N.txt` filenames start at zero. The `selected_prompt_round`
tag identifies the current selection. The uploader polls every ten seconds,
backfills existing selections, retries temporary upload failures, and exits when
the training process ends. It does not change training or the MLflow run status.

Attach the same uploader to an already-running tracked experiment without a restart:

```bash
# From implementation/; PID is the training PID in the run's status.json.
.venv/bin/python scripts/upload-prompts.py outputs/YOUR-RUN --watch 10 --owner-pid PID
```

Local outputs remain available if MLflow fails. Network requests default to a
five-second timeout with no retries; the first tracking error disables further
uploads for that attempt, and `mlflow.json` records incomplete tracking.
`CS329H_MLFLOW_ENABLED=0` disables tracking for any launcher. Preparation-only
runs do not contact MLflow. No existing results are imported, cached test scores
do not create runs, and already-running processes pick up core tracking only on their
next launch. The prompt uploader can attach to an existing tracked run separately.
Batch execution reuses completed runs and creates tracking runs for newly
started experiments. Paper runs expose `selection_source` and `evaluation_pair`
as tracking tags, and upload `recipe.json` with their other metadata.

## Score saved checkpoints

Use these commands to score the final checkpoints from completed runs.

```bash
./implementation/scripts/score-tests.sh \
  --output outputs/YOUR-BATCH/evaluation \
  outputs/YOUR-BATCH/fixed-42 outputs/YOUR-BATCH/gepa-42
./implementation/scripts/check-test-scores.sh outputs/YOUR-BATCH/evaluation --watch 10
```

For `plus-paper`, scoring verifies the saved RM fingerprint and replays every
final saved summary against its recorded target type, checking each prediction
and the aggregate over 2,000 pairs per UF dataset or 1,000 pairs for PRISM.
Reusing saved scores requires their original provenance and matching checkpoint
file hashes. The paper replay checks
the cached correct count and each row's ranking. Scoring requires consistent selection metadata.
Legacy development runs retain their original
validation replay and checkpoint summary generation. To re-verify the
final batch, pass each dataset's last attempt directory explicitly, for example
`outputs/YOUR-FINAL-BATCH/runs/uf-p-2/attempt-001`.
It saves predictions and aggregate results separately and resumes its own saved
plan on a repeated invocation. With no run paths, it discovers completed matched
fixed/GEPA comparisons under `outputs/uf-p2-results-*`, including completed
no-summary controls where present. For a custom batch name, pass run paths.
`check-test-scores.sh --prompts` displays saved GEPA instructions.

After both runs finish, `python -m experiment.crossover` scores each set of saved test summaries with both final reward checkpoints. Supply `--fixed-run`, `--gepa-run`, `--fixed-predictions`, and `--gepa-predictions`. The optional `--limit` restricts this replay to the first N rows in release order.

## Optional PRISM evaluation on PersonalRewardBench

This scorer applies a completed PLUS run's final prompt and reward checkpoint to
the PRISM release of PersonalRewardBench. It uses each of the 378 outer test users'
inner `train` preferences as summary context and scores all 3,033 inner `test`
pairs. The main PLUS comparison reports accuracy over 1,000 PRISM pairs.
[PersonalRewardBench paper](https://aclanthology.org/2025.acl-long.397/)

```bash
# From the project root. Paths passed to the launcher are relative to implementation/.
# Stage the pinned PersonalRewardBench data for the completed checkpoint's evaluation.
./implementation/scripts/score-personal-reward-bench.sh \
  --run outputs/YOUR-COMPLETED-RUN --output outputs/YOUR-PRISM-TRANSFER --prepare-only

# Execute the prepared evaluation using the cached data and saved model settings.
./implementation/scripts/score-personal-reward-bench.sh \
  --run outputs/YOUR-COMPLETED-RUN --output outputs/YOUR-PRISM-TRANSFER --offline
```

Preparation checks for exact normalized target-pair overlap with source training
histories, feedback, and RM targets. A match prevents inference. Preparation also
records shared user IDs and checks token lengths. The summary input allowance
grows within the model's native context window to retain complete histories.
Inputs beyond that window fail explicitly. Scoring checks full reward-input
lengths without truncating or dropping targets.

`plan.json` records source/checkpoint hashes, the dataset revision, overlap, token
lengths, and effective settings. `summaries.json`, `prism-predictions.json`,
and `results.json` retain the outputs, including pairwise accuracy, 95% pair
bootstrap intervals, macro user accuracy, and ties (counted as incorrect).
A new transfer evaluation generates its summaries fresh. It verifies an existing completed result against its saved summaries and predictions.
The summarizer is released before loading the reward model. A repeated completed
invocation reuses results; changed inputs require a new output directory.

## Legacy development protocol

This section describes `--protocol development`, retained for saved runs.
The current `plus-paper` protocol is specified at the top of this document.

Summaries contain history only. Released `train_*` pairs train the RM;
`reward_prompt` / `chosen` / `rejected` provide GEPA feedback and evaluation.
All methods receive equal warmup and per-round RM exposure. During a GEPA
search the RM is frozen; afterward it trains on the selected instruction's
summaries. Each round starts a fresh search, carrying forward the selected
instruction. New GEPA runs maximize `max(-10, log(sigmoid(r_chosen - r_rejected)))`; accuracy uses the
strict comparison `r_chosen > r_rejected`. Training uses PLUS's `PairWiseLoss`.

The original or custom starting prompt is identical for fixed and GEPA,
including RM warmup. Summary formatting is fixed outside GEPA's editable
instruction, with a shared maximum of 49 words. Development runs generate
summaries greedily by default and generate each requested summary.
The RM recomputes scores after training. One optimizer and scheduler persist across all training phases.
The scheduler's first step has zero LR and updates Adam's moments.

CoT reflection requests a policy after reasoning about feedback. GEPA receives
the candidate text extracted from the response using fences and a policy label.
Full responses, token counts, parse results, and feedback IDs are logged.
Development runs use the legacy parser. New paper runs record their parser
version in the configuration and recipe. The summary word limit applies only
to generated user summaries.

Malformed or empty proposals are logged and skipped. A token-capped response is
usable if it already contains a complete final fenced proposal; incomplete
proposals are skipped. A search that exhausts its budget without a usable new
proposal retains its evaluated incumbent. A candidate producing an unusable summary gets
an objective-specific penalty (-11 for log-probability) and is excluded from final selection. Before RM updates,
training summaries are prepared and selection falls back to another eligible
candidate if needed. Seed-policy, context-budget, and model-execution failures
remain fatal. Candidate text is not assigned a penalty for matching feedback
phrases or for its style; it reaches the normal summarization and scoring path.

Inputs are never silently truncated. Defaults are 15,360 LM input tokens,
16,384 reward-model tokens, 256 summary output tokens, and 2,048 reflection
output tokens. On CUDA the frozen LM uses BF16; the RM keeps FP32 parameters
with BF16 autocast. Gradient accumulation forwards one pair at a time, so batch
128 does not multiply activation memory. A final partial batch is applied with
its actual pair count. This single-device setup is not numerically identical
to upstream DeepSpeed BF16 storage and truncation.

These development runs select prompts on a validation subset of the released training rows.
Compare each custom-prompt GEPA run against a fixed run using that same starting
prompt.

## Environment, data, and checks

### Faster frozen generation with vLLM

The frozen 3B summarizer and CoT reflector can use vLLM. Reward-model training
continues in the existing environment. The inference worker uses its own
`.venv-vllm`, with CUDA 12.8-compatible vLLM/PyTorch wheels; installation does
not change `.venv` or start GPU work.

```bash
./implementation/scripts/setup-vllm.sh
./implementation/scripts/run-experiment.sh --method gepa --generation-backend vllm

# Preserve a previous full-history run's inputs in a new matched comparison.
./implementation/scripts/run-full-history.sh \
  --from-run outputs/uf-p2-gepa-full-history-10rounds \
  --output outputs/uf-p2-full-history-vllm \
  --generation-backend vllm --plan-only
```

`run-results.sh` also accepts `--generation-backend vllm`. The default remains
`transformers`, and saved plans keep their recorded backend when executed.
Changing engines requires a new run/plan. Use the same engine for both matched methods: different
kernels/batching can change outputs even with identical weights, BF16, and seeds.

New CLI runs queue up to 64 summaries per vLLM call, controlled by
`--summary-batch-size`. GPU concurrency is independent:
`--vllm-max-num-seqs 8` limits active sequences, and
`--vllm-max-num-batched-tokens 16384` controls the scheduler's token budget.
Each queued history consumes one request, including a repeated history. This applies to warmup,
search evaluation, selected-policy checks, RM summary preparation, and checkpoint
test scoring. Saved older configurations retain their original concurrency and
8,192-token budget; changing scheduler settings requires a new run.

Reflection uses the same worker. `--vllm-memory-fraction 0.45` reserves 45% of
the GPU for inference, leaving room for the RM and optimizer. Reduce active
sequences if long contexts cause KV-cache pressure; increasing the submission
queue does not require fitting every queued history on the GPU. `--batch-size`
still controls only RM gradient accumulation. Prefix caching and chunked prefill
are enabled. Larger token budgets are tuning candidates, not measured speedups.

The training environment renders/tokenizes the exact prompts and decodes returned
token IDs. Context budgets, EOS/cap checks, normalization, candidate rejection,
and per-example generation logs remain enforced. Batch generation
times in per-example records are amortized; `generation.batch` events record actual
batch wall time. `vllm-worker.log` contains engine diagnostics, and `provenance.json`
records worker versions. Workers are stopped on completion or failure.

To measure speed and normalized-output agreement on saved **training histories**,
run the following from `implementation/` when the GPU is free. It measures summary
generation and writes a separate benchmark.

```bash
HF_HOME="$PWD/.cache/huggingface" HF_HUB_OFFLINE=1 \
  uv run --cache-dir .cache/uv --no-project --python .venv/bin/python \
  python -m experiment.benchmark_generation \
  --from-run outputs/uf-p2-gepa-full-history-10rounds \
  --output outputs/generation-benchmark --examples 32
```

The benchmark reports startup separately, warms one excluded history, then compares
Transformers serial generation with batched vLLM. No speedup or exact output parity
is assumed before measuring. Checkpoint scoring reuses the saved backend
and replays the saved final summaries for paper runs.

For throughput tuning on **big**, export exact training requests once and compare
submission size, active sequences, and token budget separately on an idle GPU:

```bash
.venv/bin/python scripts/prepare-vllm-benchmark.py \
  --from-run outputs/YOUR-RUN --output outputs/throughput-requests.json --examples 64
.venv-vllm/bin/python scripts/benchmark-small-vllm.py \
  --model /path/to/the/exported/model/snapshot \
  --requests outputs/throughput-requests.json --memory-fraction 0.45 \
  --cases 8:8:8192 64:8:8192 64:8:16384 64:8:32768 64:12:16384 \
  --trials 3 --output outputs/throughput-big
```

Despite its original filename, the benchmark runs on the local GPU, including
big. Each case is `QUEUE:SEQUENCES:TOKENS`. Cases use fresh engines; repeated trials
clear prefix caches and exclude startup and a distinct warmup history. Reports
include summaries/s, input/output tokens/s, prefix hits, preemptions, output caps,
source-text agreement, and peak device memory. The optional `--quantization fp8`
benchmarks a separate quantized configuration; it does not change experiment
generation. A paused training process retains VRAM, so it is insufficient to
make an occupied GPU available for a second engine.

The optional two-machine benchmark uses an SSH alias named `small` for your
GPU host. The setup command stages the environment and cached summarizer
revision from the current full-data run on that host.

```bash
./implementation/scripts/setup-small-vllm.sh
# Run on the host with the NVIDIA driver installed.
ssh small 'cd ~/cs329h-vllm-benchmark && .venv/bin/python benchmark-small-vllm.py'
```

Setup copies the model weights (about 6 GiB), the pinned vLLM environment, and
32 distinct tokenized training histories plus one excluded warmup history. It
does not start GPU work and can be rerun after a transfer interruption. The
benchmark runs batches of 1, 2, and 4 in separate processes with 85% of the remote
GPU memory available to vLLM. It writes per-batch logs, raw outputs, sampled peak
device VRAM, and `results/TIMESTAMP/results.json` under
`~/cs329h-vllm-benchmark/`. Use `--batch-sizes`, `--memory-fraction`, or `--gpu`
to change the remote benchmark, or `--check-only` to validate the staged files
without CUDA. Source timings are taken from the saved live run for those same
histories; they are not a controlled two-GPU comparison or an end-to-end training
speedup. The active local experiment is unaffected.

### Base environment

Install both environments on a fresh final-run host.

```bash
./implementation/scripts/setup-env.sh
./implementation/scripts/setup-vllm.sh
./implementation/scripts/download-data.sh
./implementation/scripts/download-models.sh
```

Setup installs Python 3.12, PyTorch 2.7.1 with CUDA 12.8, and the pinned model
dependencies in `.venv`. The vLLM worker runs in `.venv-vllm`. Models are cached in `.cache/huggingface` (or `HF_HOME`).
Experiment loading is local-only; downloads are a separate step. PLUS and GEPA
are bundled source directories. The lightweight PLUS path defers optional
DeepSpeed/FlashAttention imports; PPO/distributed training needs its own full
environment. Installed versions are recorded in `environment.freeze.txt`.

Released data live in `data/upstream/data/DATASET/{train,test}.jsonl`.
`data/release-audit.json` records the full audit. Under the legacy development
split at seed 42, UF-P2 has
8,332 eligible training rows and 1,000 validation rows. The audit excludes 668 training rows: two own-target leaks, two identical
chosen/rejected pairs, and 664 histories containing validation targets. Repeated
training pairs remain, so report optimizer updates and exposure as well as rows.
UF-P4 is blocked by inconsistent labels; PRISM is blocked by target leaks. Raw
release files are never modified. The current `plus-paper` protocol preserves
all released rows, reports these issues, and makes no additional holdout split.

From `implementation/`, run the offline CPU checks:

```bash
uv run --no-project --python .venv/bin/python python scripts/smoke.py
uv run --no-project --python .venv/bin/python python -m unittest discover -s tests
```

For CUDA allocation or initialization problems, run
`./implementation/scripts/check-cuda.sh` from the workspace; it saves a timed
hardware/runtime diagnostic without loading model weights. `--runtime-only`
checks the bundled CUDA runtime without importing PyTorch.

Upstream revisions are recorded in `upstream-sources.json`: PLUS
`4f0e7f9103422b3b45845e7f170c546504c2e269` and GEPA
`ce5b0d6e3d6af6c6dbec6de2c54536bbb961d309`. Their licenses and attribution remain
in `plus/` and `gepa/`. New runs hash the current bundled sources in
`provenance.json`; updates to those sources are manual.
