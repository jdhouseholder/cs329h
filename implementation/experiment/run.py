"""Run a fixed-prompt, no-summary, or CoT GEPA experiment on released PLUS data."""

import argparse
from contextlib import ExitStack
import hashlib
import os
import random
import re
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path

from experiment.data import audit_examples, load_examples, split_training, verify_paper_data_hashes
from experiment.batch_control import PlannedBatchStop, STOP_EXIT_CODE, check_batch_stop
from experiment.progress import event, monitor_run, phase
from experiment.generations import generation_context
from experiment.provenance import atomic_json, execution_manifest, package_hashes, vendored_sources
from experiment.prompts import read_prompt0, read_reflection_prompt
from experiment.reflection import resolve_reflection_settings
from experiment.inference import add_arguments as add_inference_arguments, settings as inference_settings
from experiment.tracking import log_metrics, track_run
from experiment.protocol import (
    PAPER_EVALUATION_SOURCE, resolve_protocol, rollout_batches, recipe_details, saved_selection_source,
    validate_execution_protocol,
)
from experiment.scoring import DEFAULT_SEARCH_OBJECTIVE, SEARCH_OBJECTIVES
from experiment.summary import SUMMARY_TASK_VERSIONS

ROOT = Path(__file__).resolve().parents[1]


class SearchLogger:
    """Distinguish rejected proposal text from failed reflection execution."""

    def __init__(self, path):
        self.path = path
        self.errors = []
        self.valid_proposals = 0
        self.invalid_proposals = 0

    def log(self, message):
        message = str(message)
        event("gepa", message)
        with self.path.open("a") as handle:
            handle.write(message + "\n")
        # The rest of a GEPA log record may contain verbatim model output.
        # Count only GEPA's event prefix, even when the proposal quotes a log.
        payload = re.sub(r"^Iteration \d+: ", "", message, count=1)
        markers = (
            "Per-task reflection failed:", "Exception building reflective dataset:",
            "Batched reflection failed",
        )
        if payload.startswith(markers):
            self.errors.append(message)
        elif payload.startswith("Proposed new text for summary_instructions:"):
            self.valid_proposals += 1
        elif payload.startswith("Reflection returned no text updates;"):
            self.invalid_proposals += 1
            event("gepa.proposal", "Skipped malformed proposal; continuing search",
                  invalid_proposals=self.invalid_proposals, valid_proposals=self.valid_proposals)

    def raise_for_errors(self):
        if self.errors:
            raise RuntimeError(f"GEPA reflection failed; this is not a valid null result. See {self.path}: {self.errors[0]}")


def select_search_candidate(result, rejected_instructions):
    """Exclude unusable instructions even if GEPA stored an earlier good score."""
    eligible = [index for index, candidate in enumerate(result.candidates)
                if candidate["summary_instructions"] not in rejected_instructions]
    if not eligible:
        raise RuntimeError("GEPA has no candidate with usable summaries.")
    return max(eligible, key=lambda index: result.val_aggregate_scores[index])


def select_trainable_candidate(result, search_adapter, train):
    """Generate required training summaries before committing to RM updates.

    Return the exact successful draws for train_reward. A policy that passed the
    validation rows can still fail on a training history; reject it before any
    weights change and try the next valid candidate in validation-score order.
    """
    from experiment.summary import SummaryOutputError

    while True:
        index = select_search_candidate(result, search_adapter.rejected_instructions)
        instruction = result.candidates[index]["summary_instructions"]
        try:
            draws = search_adapter.base.summarize_examples(train, instruction)
            summaries = []
            for position, (example, summary) in enumerate(zip(train, draws, strict=True)):
                summaries.append(summary)
                event("summaries", "Checking selected policy before RM training",
                      candidate=index, index=position + 1, total=len(train), example_id=example.example_id)
        except SummaryOutputError as error:
            search_adapter.reject_instruction(instruction, error)
            continue
        return index, summaries


def search_summary(result, logger, initial_instruction, *, selected_index=None, rejected_instructions=(),
                   search_objective=DEFAULT_SEARCH_OBJECTIVE):
    """Report prompt effects at one frozen RM, separately from subsequent training."""
    def measured(index, field):
        diagnostics = getattr(result, "val_aggregate_subscores", None)
        if diagnostics and field in diagnostics[index]:
            return diagnostics[index][field]
        if search_objective != "probability":
            raise ValueError("Log-probability search requires separately measured probability and accuracy")
        if field == "probability":
            return result.val_aggregate_scores[index]
        scores = result.val_subscores[index].values()
        return sum(score > 0.5 for score in scores) / len(scores)

    selected_index = result.best_idx if selected_index is None else selected_index
    selected = result.candidates[selected_index]
    rejected_count = sum(candidate.get("summary_instructions") in rejected_instructions for candidate in result.candidates)
    return {
        "search_objective": search_objective,
        "seed_objective_score": result.val_aggregate_scores[0],
        "selected_objective_score": result.val_aggregate_scores[selected_index],
        "seed_preference_probability": measured(0, "probability"),
        "selected_preference_probability": measured(selected_index, "probability"),
        "seed_accuracy": measured(0, "accuracy"),
        "selected_accuracy": measured(selected_index, "accuracy"),
        "selected_candidate": selected_index,
        "fully_evaluated_candidates": len(result.candidates) - rejected_count,
        "summary_rejected_candidates": len(rejected_instructions),
        "instruction_rejected_candidates": 0,
        "proposal_attempts": logger.valid_proposals + logger.invalid_proposals,
        "fully_evaluated_challengers": sum(
            candidate.get("summary_instructions") not in rejected_instructions
            for candidate in result.candidates[1:]
        ),
        "valid_proposals": logger.valid_proposals,
        "invalid_proposals": logger.invalid_proposals,
        "instruction_changed": selected["summary_instructions"] != initial_instruction,
    }


def write_json(path, value):
    atomic_json(path, value)


def sampled(rows, limit, seed):
    rows = list(rows)
    random.Random(seed).shuffle(rows)
    return rows[:limit] if limit else rows


def fingerprint(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def prepare(args, output):
    selection = saved_selection_source(vars(args))
    source = ROOT / "data/upstream/data" / args.dataset
    train_path, test_path = source / "train.jsonl", source / "test.jsonl"
    paper = getattr(args, "protocol", "development") == "plus-paper"
    data_hashes = {path.name: fingerprint(path) for path in (train_path, test_path)}
    if paper:
        verify_paper_data_hashes(ROOT, args.dataset, data_hashes)
    released_train = load_examples(train_path, args.dataset)
    released_test = load_examples(test_path, args.dataset)
    audit = audit_examples(released_train, released_test, evaluation_pair=getattr(args, "evaluation_pair", "reward"))
    if paper:
        audit["policy"] = "Preserve the authors' released rows and histories, including known data issues."
        audit["warnings"] = [message.replace("are excluded during split preparation", "are retained under plus-paper")
                             for message in audit["warnings"]]
    write_json(output / "data-audit.json", audit)
    for warning in audit.get("warnings", []):
        print(f"Data note: {warning}", flush=True)
    if audit.get("blockers") and not paper:
        raise ValueError(f"Released data need review before this run: {audit['blockers']}. See {output / 'data-audit.json'}")
    if paper:
        if getattr(args, "history_bundle", None):
            raise ValueError("plus-paper requires the original released histories")
        train, evaluation_rows = released_train, released_test
        split = None
    else:
        split = split_training(released_train, validation_fraction=args.validation_fraction, seed=args.split_seed)
        train = sampled(split.train, args.train_limit, args.split_seed)
        evaluation_rows = sampled(split.validation, args.validation_limit, args.split_seed + 1)
    if not train or not evaluation_rows:
        raise ValueError("Training and evaluation each require at least one row.")
    instructions = {example.seed_instruction for example in train}
    if len(instructions) != 1:
        raise ValueError("Expected one shared seed instruction on the training rows.")
    seed_instruction = instructions.pop()
    metadata = {
        "dataset": args.dataset,
        "split_seed": args.split_seed,
        "train_source_sha256": data_hashes["train.jsonl"],
        "test_source_sha256": data_hashes["test.jsonl"],
        "released_train_rows": len(released_train),
        "released_test_rows": len(released_test),
        "train_ids": [e.example_id for e in train],
        # Saved runs use this key for final evaluation IDs in the paper protocol.
        "validation_ids": [e.example_id for e in evaluation_rows],
        "excluded_train_ids": [] if paper else split.excluded_train_ids,
        "split_details": {"protocol": "plus-paper", "validation_source": PAPER_EVALUATION_SOURCE,
                          "additional_validation_split": False, "row_filtering": False} if paper else split.info,
        "selection_source": selection,
        "evaluation_source": PAPER_EVALUATION_SOURCE if paper else "training_holdout",
        "evaluation_pair": getattr(args, "evaluation_pair", "reward"),
    }
    if paper:
        metadata["split_details"]["selection_source"] = "current_rollout_reward_pairs"
    if getattr(args, "history_bundle", None):
        from experiment.history import HistoryBundle

        bundle = HistoryBundle.load(args.history_bundle)
        initial_instruction = read_prompt0(args.prompt0) if getattr(args, "prompt0", None) else seed_instruction
        bundle.verify_run(args, metadata, initial_instruction)
        train, evaluation_rows, released_test = (bundle.apply(rows) for rows in (train, evaluation_rows, released_test))
        snapshot = output / "history-bundle.json"
        shutil.copyfile(args.history_bundle, snapshot)
        metadata["history"] = {"mode": bundle.value["mode"], "sha256": fingerprint(snapshot),
                               "statistics": bundle.value["statistics"], "budget": bundle.value["budget"]}
    write_json(output / "split.json", metadata)
    label = "final test" if paper else "validation"
    print(f"Prepared {len(train)} training and {len(evaluation_rows)} {label} rows.", flush=True)
    return train, evaluation_rows, released_test, seed_instruction


def evaluate(adapter, examples, instruction, output):
    with phase("evaluation", "Scoring preference pairs", pairs=len(examples), destination=output.name):
        batch = adapter.evaluate(examples, {"summary_instructions": instruction})
    write_json(output, batch.outputs)
    return {
        "examples": len(batch.outputs),
        "scored_pair": batch.outputs[0]["scored_pair"],
        "accuracy": sum(row["accuracy"] for row in batch.outputs) / len(batch.outputs),
        "mean_preference_probability": sum(row["probability"] for row in batch.outputs) / len(batch.outputs),
        "mean_log_preference_probability": sum(row["log_probability"] for row in batch.outputs) / len(batch.outputs),
        "search_objective": adapter.search_objective,
        "mean_objective_score": sum(batch.scores) / len(batch.scores),
    }


def run(args):
    if getattr(args, "resume", None):
        raise ValueError("Training recovery has been removed; start a new run in a new output directory")
    resolve_protocol(args, ROOT)
    if not getattr(args, "prepare_only", False):
        validate_execution_protocol(vars(args))
    vars(args).update(inference_settings(vars(args)))
    # Keep old plans reproducible; new comparison plans explicitly select PLUS.
    args.rm_scheduler = getattr(args, "rm_scheduler", "constant")
    prompt_path = getattr(args, "prompt0", None)
    prompt0 = read_prompt0(prompt_path) if prompt_path else None
    if prompt_path:
        args.prompt0 = str(Path(prompt_path).expanduser().resolve())
    reflection_prompts = {}
    for kind in ("template", "system"):
        key = f"reflection_{kind}"
        path = getattr(args, key, None)
        if path:
            text = read_reflection_prompt(path, kind)
            sha256 = hashlib.sha256(text.encode()).hexdigest()
            saved_hash = getattr(args, key + "_sha256", sha256)
            if saved_hash != sha256:
                raise ValueError(f"Saved reflection {kind} content changed: {path}")
            setattr(args, key, str(Path(path).expanduser().resolve()))
            setattr(args, key + "_sha256", sha256)
            reflection_prompts[kind] = text
    if getattr(args, "history_bundle", None):
        args.history_bundle = str(Path(args.history_bundle).expanduser().resolve())
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    output = Path(args.output) if args.output else ROOT / "outputs" / f"{args.dataset}-{args.method}-{args.seed}-{timestamp}"
    output = output.resolve()
    check_batch_stop(output)
    resolve_reflection_settings(args, output)
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "config.json", vars(args))
    with track_run(output, vars(args)), monitor_run(output), ExitStack() as resources:
        _run(args, output, prompt0=prompt0, reflection_prompts=reflection_prompts, resources=resources)


def _run(args, output, prompt0=None, *, reflection_prompts, resources):
    started = time.monotonic()
    with phase("data", "Auditing and preparing splits", dataset=args.dataset):
        train, evaluation_rows, test, seed_instruction = prepare(args, output)
    if prompt0 is not None:
        seed_instruction = prompt0
    elif getattr(args, "summary_task_version", "legacy") != "legacy":
        from experiment.summary import seed_guidance

        seed_instruction = seed_guidance(args.summary_task_version)
    (output / "seed-instruction.txt").write_text(seed_instruction + "\n", encoding="utf-8")
    if getattr(args, "summary_task_version", "legacy") != "legacy":
        from experiment.summary import render_plus_instruction

        (output / "summary-contract.txt").write_text(
            render_plus_instruction("[Editable extraction guidance]", args.summary_task_version) + "\n", encoding="utf-8")
    event("prompt0", "Using initial shared instruction",
          source=getattr(args, "prompt0", None) or ("PLUS dataset" if args.summary_task_version == "legacy"
                                                    else args.summary_task_version),
          used_for_summaries=args.method != "none")
    for kind, text in reflection_prompts.items():
        (output / f"reflection-{kind}.txt").write_text(text + "\n", encoding="utf-8")
    write_json(output / "recipe.json", recipe_details(args))
    if args.prepare_only:
        print(f"Data preparation passed: {output}")
        return
    paper = args.protocol == "plus-paper"

    if args.deterministic:
        # cuBLAS reads this during CUDA context creation, before training starts.
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    with phase("imports", "Loading PyTorch, Transformers, PLUS and GEPA"):
        import numpy as np
        import torch
        from gepa import optimize

        from experiment.adapter import SummaryAdapter, default_reflection_template
        from experiment.models import load_frozen_lm, RewardModel, REFLECTION_SYSTEM
        from experiment.search_adapter import SearchAdapter
        from experiment.summary import SUMMARY_CONTRACT

    batches, dropped_ids = rollout_batches(train, args)
    if len(batches) != args.rounds:
        raise ValueError("Training round plan differs from the saved configuration")
    if args.method == "gepa":
        reflection_rows = min(map(len, batches))
        if args.reflection_minibatch_size > reflection_rows:
            raise ValueError("Reflection minibatch size cannot exceed the current training rollout.")
        selection_rows = reflection_rows if paper else len(evaluation_rows)
        if args.max_metric_calls < 2 * selection_rows + 2 * args.reflection_minibatch_size:
            raise ValueError("GEPA budget must cover the initial selection set, one proposal, and candidate "
                             "selection (2*selection_rows+2*reflection_minibatch_size).")
    with phase("reproducibility", "Recording execution inputs before model startup"):
        inputs = execution_manifest(vars(args), root=ROOT, rollouts=batches, dropped_ids=dropped_ids)
        write_json(output / "execution-inputs.json", inputs)

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable in this session. Run on the workstation with the NVIDIA driver accessible.")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.use_deterministic_algorithms(args.deterministic)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = args.deterministic
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    event("reproducibility", "Configured random seeds and numerical settings",
          training_seed=args.seed, split_seed=args.split_seed, deterministic=args.deterministic,
          cublas_workspace_config=os.environ.get("CUBLAS_WORKSPACE_CONFIG"), tf32=False)

    class NoSummary:
        def summarize(self, history_messages, instruction):
            return ""

    with phase("startup", "Initializing models from local cache", device=args.device, torch_version=torch.__version__, cuda_build=torch.version.cuda):
        summarizer = NoSummary() if args.method == "none" else load_frozen_lm(vars(args), output=output)
        if hasattr(summarizer, "close"):
            resources.callback(summarizer.close)
        # Reset the RM seed independently of the summarizer's initialization.
        torch.manual_seed(args.seed)
        reward = RewardModel(args.reward_model, device=args.device, learning_rate=args.learning_rate,
                             max_length=args.max_reward_tokens, padding_side=getattr(args, "reward_padding_side", "left"),
                             reward_arithmetic=args.reward_arithmetic)
        if args.device == "cuda":
            event("startup.gpu", "Models initialized", name=torch.cuda.get_device_name(),
                  allocated_gib=round(torch.cuda.memory_allocated() / 1024**3, 3),
                  reserved_gib=round(torch.cuda.memory_reserved() / 1024**3, 3))
    reflection_template = default_reflection_template(args.protocol, args.summary_task_version)
    if paper and args.summary_task_version == "legacy":
        (output / "summary-contract.txt").write_text(
            "PLUS released context followed by the extraction instruction in one user turn.\n"
            "Parse after the last ##Summary marker; no added system contract or word trimming.\n")
    elif not paper:
        (output / "summary-contract.txt").write_text(SUMMARY_CONTRACT + "\n")
    if args.method == "gepa":
        reflection_template = reflection_prompts.get("template", reflection_template)
        reflection_system = reflection_prompts.get("system", REFLECTION_SYSTEM)
        summarizer.reflection_system = reflection_system
        (output / "reflection-template.txt").write_text(reflection_template + "\n")
        (output / "reflection-system.txt").write_text(reflection_system + "\n")
        event("reflection.config", "Configured GEPA reflection",
              max_new_tokens=args.reflection_tokens, minibatch_size=args.reflection_minibatch_size,
              sampling=getattr(summarizer, "reflection_sampling", None),
              max_metric_calls=args.max_metric_calls, max_proposals=args.max_proposals)
    instruction = seed_instruction
    with phase("reproducibility", "Fingerprinting initial reward parameters"):
        initial_fingerprint = reward.parameter_fingerprint()
    warmup_epochs = 0 if paper else args.epochs
    total_steps = sum((len(rows) + args.batch_size - 1) // args.batch_size * args.epochs for rows in batches)
    total_steps += (len(train) + args.batch_size - 1) // args.batch_size * warmup_epochs
    training_plan = reward.configure_training(total_steps, schedule=args.rm_scheduler)
    training_plan.update(
        train_examples=len(train), effective_pair_batch_size=args.batch_size,
        micro_pair_batch_size=1, warmup_epochs=warmup_epochs,
        epochs_per_round=args.epochs, rounds=args.rounds,
        total_pair_exposures=len(train) * warmup_epochs + sum(len(rows) * args.epochs for rows in batches),
        parameter_dtype="float32", cuda_forward_dtype="bfloat16",
    )
    if paper:
        training_plan.update(protocol=args.protocol, rollout_batch_size=args.rollout_batch_size,
                             episodes=1, drop_last=True, dropped_train_ids=dropped_ids,
                             rm_summary_timing="before_prompt_update",
                             rollout_ids=[[row.example_id for row in rows] for rows in batches])
    write_json(output / "rm-training.json", training_plan)
    event("reward.plan", "Configured reward-model training", **{
        key: value for key, value in training_plan.items() if key not in {"rollout_ids", "dropped_train_ids"}
    })
    provenance = {
        "torch": torch.__version__, "models": {"reward": args.reward_model, "summarizer": args.summarizer},
        "reward_initial_sha256": initial_fingerprint,
        "deterministic": args.deterministic, "training_seed": args.seed, "split_seed": args.split_seed,
        "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"), "tf32": False,
        "generation": getattr(summarizer, "backend_metadata", inference_settings(vars(args))),
    }
    provenance["experiment_source_sha256"] = {path.name: fingerprint(path) for path in sorted(Path(__file__).parent.glob("*.py"))}
    freeze = ROOT / "environment.freeze.txt"
    if freeze.exists():
        shutil.copyfile(freeze, output / "environment.freeze.txt")
    provenance.update(vendored_sources(ROOT))
    for name, backend in (("reward", reward), ("summarizer", summarizer)):
        provenance["models"][name + "_revision"] = getattr(
            getattr(getattr(backend, "model", None), "config", None), "_commit_hash", None
        ) or getattr(backend, "model_revision", None)
    write_json(output / "provenance.json", provenance)
    write_json(output / "summary-cache.json", {"enabled": False, "examples": len(train),
               "missing_examples": len(train), "reused_examples": 0, "sources": [], "reason": "disabled"})
    # Route final-scoring rows to their eval pairs. Search uses rollout reward pairs.
    adapter = SummaryAdapter(summarizer, reward, use_summary=args.method != "none",
                             memoize_summaries=False, search_objective=args.search_objective,
                             reward_arithmetic=args.reward_arithmetic,
                             eval_pair_ids=[row.example_id for row in test]
                             if args.evaluation_pair == "eval" else ())
    def train_reward(epoch_seed, epochs, rows=None, prepared_summaries=None):
        rows = train if rows is None else rows
        pairs = []
        summaries = adapter.summarize_examples(rows, instruction) if prepared_summaries is None else prepared_summaries
        for index, (example, summary) in enumerate(zip(rows, summaries, strict=True)):
            event("summaries", "Preparing RM summary", index=index + 1, total=len(rows), example_id=example.example_id)
            pair = example.train_pair
            pairs.append((summary if args.method != "none" else None,
                          pair.prompt, pair.chosen, pair.rejected))
        options = {"shuffle": False} if paper else {}
        result = reward.train_pairs(pairs, epochs=epochs, batch_size=args.batch_size, seed=epoch_seed, **options)
        with phase("reproducibility", "Fingerprinting trained reward parameters", phase_seed=epoch_seed):
            result["parameter_sha256"] = reward.parameter_fingerprint()
        result["phase_seed"] = epoch_seed
        return result

    if paper:
        metrics = {"warmup": {"examples": 0, "optimizer_steps": 0, "accuracy": None, "loss": None,
                              "parameter_sha256": initial_fingerprint}, "rounds": [],
                   "protocol": args.protocol, "evaluation_source": PAPER_EVALUATION_SOURCE,
                   "selection_source": "rollout"}
    else:
        with generation_context(phase="warmup"), phase("warmup", "Initial reward-model training"):
            metrics = {"warmup": train_reward(args.seed, args.epochs), "rounds": []}
    write_json(output / "metrics.json", metrics)
    log_metrics("rm_train", metrics["warmup"], step=0)
    for round_index in range(args.rounds):
        event("round", "Starting", index=round_index + 1, total=args.rounds, method=args.method)
        record = {"round": round_index, "summary_task_version": args.summary_task_version}
        round_train = batches[round_index]
        rollout_summaries = None
        if paper:
            with generation_context(phase="rollout", round=round_index):
                rollout_summaries = list(adapter.summarize_examples(round_train, instruction))
            record["rm_summary_instruction"] = instruction
        if args.method == "gepa":
            reset_reflection = getattr(summarizer, "reset_reflection", None)
            if reset_reflection is not None:
                reset_reflection(args.seed + round_index)
            logger = SearchLogger(output / f"gepa-round-{round_index}.log")
            search_adapter = SearchAdapter(
                adapter, instruction,
                allowed_example_ids={row.example_id for row in round_train} if paper else None,
                incoming_rollout=(round_train, rollout_summaries) if paper else None,
            )
            with generation_context(phase="search", round=round_index):
                result = optimize(
                    seed_candidate={"summary_instructions": instruction},
                    trainset=round_train,
                    # Rollout selection scores candidates on this round's training
                    # rows and reward pairs with the RM frozen before its update,
                    # as PLUS's PPO step does.
                    valset=round_train if paper else evaluation_rows,
                    adapter=search_adapter,
                    reflection_lm=summarizer,
                    reflection_prompt_template=reflection_template,
                    max_metric_calls=args.max_metric_calls,
                    perfect_score=adapter.perfect_score,
                    reflection_minibatch_size=args.reflection_minibatch_size,
                    run_dir=str(output / f"gepa-round-{round_index}"),
                    write_agent_state=True,
                    seed=args.seed + round_index,
                    raise_on_exception=True,
                    logger=logger,
                    stop_callbacks=lambda state: bool(logger.errors) or (
                        args.max_proposals > 0 and logger.valid_proposals + logger.invalid_proposals >= args.max_proposals
                    ),
                )
            logger.raise_for_errors()
            stop_reasons = [
                reason for reason, reached in (
                    ("metric_budget", result.total_metric_calls >= args.max_metric_calls),
                    ("proposal_limit", args.max_proposals > 0 and
                     logger.valid_proposals + logger.invalid_proposals >= args.max_proposals),
                ) if reached
            ]
            # GEPA can return a partial result after an external stop (gepa.stop).
            # Do not select from it, train on it or evaluate it as a completed round.
            if not stop_reasons:
                raise RuntimeError(f"GEPA search in round {round_index} stopped before its configured limits")
            if paper:
                # Candidate scores and validity come only from this rollout.
                # An unusable later rollout fails when reached; its histories
                # must not change this round's winning instruction.
                selected_index = select_search_candidate(result, search_adapter.rejected_instructions)
            else:
                with generation_context(phase="train_summary_check", round=round_index):
                    selected_index, rollout_summaries = select_trainable_candidate(result, search_adapter, round_train)
            record["search"] = search_summary(
                result, logger, instruction, selected_index=selected_index,
                rejected_instructions=search_adapter.rejected_instructions,
                search_objective=args.search_objective,
            )
            record["search"]["stop_reasons"] = stop_reasons
            write_json(output / f"summary-rejections-{round_index}.json", search_adapter.rejected_instructions)
            write_json(output / f"search-{round_index}.json", record["search"])
            event("gepa.search", "Search complete against frozen reward model",
                  round=round_index, **record["search"])
            instruction = result.candidates[selected_index]["summary_instructions"]
            record["metric_calls"] = result.total_metric_calls
            log_metrics("search", {**record["search"], "metric_calls": result.total_metric_calls}, step=round_index + 1)
        # RM updates only after optimize returns; every next GEPA call is fresh.
        with generation_context(phase="rm_train", round=round_index):
            record["rm_train"] = train_reward(args.seed + round_index + 1, args.epochs,
                                               round_train, rollout_summaries)
        evaluation_key = "evaluation" if paper else "validation"
        # PLUS scores the final checkpoint after its last RM update.
        if not paper or round_index == args.rounds - 1:
            with generation_context(phase=evaluation_key, round=round_index):
                record[evaluation_key] = evaluate(adapter, evaluation_rows, instruction,
                                                  output / f"{evaluation_key}-{round_index}.json")
        (output / f"instruction-{round_index}.txt").write_text(instruction + "\n")
        metrics["rounds"].append(record)
        write_json(output / "metrics.json", metrics)
        log_metrics("rm_train", record["rm_train"], step=round_index + 1)
        if evaluation_key in record:
            log_metrics(evaluation_key, record[evaluation_key], step=round_index + 1)
    with phase("checkpoint", "Saving reward model", destination=str(output / "reward-model")):
        reward.save(output / "reward-model")
        if paper:
            metrics["checkpoint_artifacts_sha256"] = package_hashes(output / "reward-model")
    (output / "selected-instruction.txt").write_text(instruction + "\n")
    if args.evaluate_test:
        if paper:
            metrics["test"] = dict(metrics["rounds"][-1]["evaluation"])
            shutil.copyfile(output / f"evaluation-{args.rounds - 1}.json", output / "test-predictions.json")
        else:
            with generation_context(phase="test"):
                metrics["test"] = evaluate(adapter, test, instruction, output / "test-predictions.json")
        log_metrics("test", metrics["test"])
    metrics["elapsed_seconds"] = time.monotonic() - started
    metrics["elapsed_seconds_scope"] = "entire_run"
    write_json(output / "metrics.json", metrics)
    log_metrics("run", {"elapsed_seconds": metrics["elapsed_seconds"]})
    print(f"Pilot complete: {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--protocol", choices=("development", "plus-paper"), default="development",
                        help="plus-paper preserves the released train/test split and uses one pass of rollout updates.")
    parser.add_argument("--dataset", choices=["uf-p-2", "uf-p-4", "prism"], default="uf-p-2")
    parser.add_argument("--evaluation-pair", choices=("reward", "eval"),
                        help="Target pairs for reported accuracy (plus-paper: eval, as in PLUS); reward "
                             "is supported for read-only historical preparation. Training feedback and rollout selection use reward "
                             "pairs and RM updates use train pairs.")
    parser.add_argument("--selection-source", choices=("rollout", "validation"),
                        help="Rows that score GEPA's candidates. plus-paper default: rollout, each round's training "
                             "rows and reward pairs. development uses its training holdout.")
    parser.add_argument("--method", choices=["fixed", "none", "gepa"], default="fixed")
    parser.add_argument("--prompt0", metavar="PATH",
                        help="UTF-8 file with the initial shared instruction. Paper runs default to the selected "
                             "task's extraction guidance. The legacy task uses the released PLUS prompt.")
    parser.add_argument("--history-bundle", metavar="PATH",
                        help="Prepared expanded-history bundle; defaults to the released histories.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--split-seed", type=int, default=42, help="Fixed data split and row selection, independent of training seed.")
    parser.add_argument("--deterministic", action=argparse.BooleanOptionalAction, default=True,
                        help="Require deterministic PyTorch operations; unsupported operations fail explicitly.")
    parser.add_argument("--train-limit", type=int, help="Training rows; 0 uses all eligible training rows.")
    parser.add_argument("--validation-limit", type=int, help="Development holdout rows from the training split (0 uses all).")
    parser.add_argument("--validation-fraction", type=float,
                        help="Fraction of distinct training feedback prompts reserved for development validation.")
    parser.add_argument("--rounds", type=int, help="Development rounds; plus-paper derives rounds from the rollout size.")
    parser.add_argument("--epochs", type=int, help="RM epochs per update phase (default: 1).")
    parser.add_argument("--batch-size", type=int, help="Effective RM pair batch (development: 128; plus-paper: 256).")
    parser.add_argument("--rollout-batch-size", type=int, help="Training rows per PLUS co-adaptation step (default: 256).")
    parser.add_argument("--max-proposals", type=int,
                        help="Optional reflection-attempt limit; 0/default uses only the GEPA metric-call budget.")
    parser.add_argument("--rm-scheduler", choices=["constant", "plus"], default="plus",
                        help="PLUS: 3%% LR warmup, then cosine decay to 10%% over all RM updates. Constant preserves old pilots.")
    parser.add_argument("--max-metric-calls", type=int,
                        help="GEPA metric-call threshold per round, including screens and full evaluations "
                             "(plus-paper: 8 x selection rows + 42, so 2090 for 256-row rollouts).")
    parser.add_argument("--learning-rate", type=float, default=9e-6)
    parser.add_argument("--search-objective", choices=SEARCH_OBJECTIVES,
                        help="GEPA fitness (default: log_probability, with PRISM's -10 floor); probability replays legacy runs.")
    parser.add_argument("--max-input-tokens", type=int, default=15360)
    parser.add_argument("--max-reward-tokens", type=int, default=16384)
    parser.add_argument("--summary-tokens", type=int, default=256)
    parser.add_argument("--summary-task-version", choices=SUMMARY_TASK_VERSIONS,
                        help="Fixed PLUS summary task: fixed-v1 requests under 50 words; fixed-100-v1 under 100; "
                             "fixed-prism-v1 (PRISM's default) under 100 with PRISM's seed guidance.")
    parser.add_argument("--summary-cache", action=argparse.BooleanOptionalAction, default=False,
                        help="New training runs require fresh summary generation.")
    parser.add_argument("--reflection-template", metavar="PATH",
                        help="Saved GEPA reflection template, containing <curr_param> and <side_info>.")
    parser.add_argument("--reflection-system", metavar="PATH",
                        help="Saved reflection system prompt to reproduce an earlier recipe.")
    # Saved batch configs carry these hashes so the child can verify the exact
    # contents it reads before it uses a custom reflection prompt.
    parser.add_argument("--reflection-template-sha256", default=argparse.SUPPRESS, help=argparse.SUPPRESS)
    parser.add_argument("--reflection-system-sha256", default=argparse.SUPPRESS, help=argparse.SUPPRESS)
    parser.add_argument("--reflection-tokens", type=int,
                        help="CoT reflection output cap (default: 2048, or saved batch setting).")
    parser.add_argument("--reflection-minibatch-size", type=int,
                        help="Training examples per reflection and parent/child screen (plus-paper: 3; otherwise 1, or saved batch setting).")
    parser.add_argument("--summarizer", default="Qwen/Qwen2.5-3B-Instruct")
    parser.add_argument("--reward-model", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--output", help="New output directory; existing paths are never reused.")
    parser.add_argument("--prepare-only", action="store_true", help="Audit and split data without models or GPU.")
    parser.add_argument("--evaluate-test", action="store_true",
                        help="Score the final checkpoint in development runs. Paper runs do this after the last update.")
    add_inference_arguments(parser)
    args = parser.parse_args()
    if args.summary_cache:
        parser.error("New training runs generate fresh summaries; omit --summary-cache")
    try:
        resolve_protocol(args, ROOT)
        vars(args).update(inference_settings(vars(args)))
    except ValueError as error:
        parser.error(str(error))
    if min(args.train_limit, args.validation_limit) < 0 or min(args.rounds, args.epochs, args.batch_size, args.max_metric_calls) < 1:
        parser.error("Limits must be nonnegative and rounds, epochs, batch size, and metric budget positive.")
    if not all(0 <= seed < 2**32 for seed in (args.seed, args.split_seed)):
        parser.error("Seeds must be between 0 and 2**32 - 1.")
    if args.max_proposals < 0:
        parser.error("Proposal limit must be nonnegative; zero means unlimited")
    try:
        run(args)
    except PlannedBatchStop as error:
        print(f"Intentional batch stop: {error}", flush=True)
        raise SystemExit(STOP_EXIT_CODE) from None


if __name__ == "__main__":
    main()
