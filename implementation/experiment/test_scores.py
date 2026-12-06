"""Measure pairwise accuracy for saved experiment checkpoints."""

import argparse
import csv
import gc
import hashlib
from importlib import metadata
import json
import math
import os
from pathlib import Path
import statistics
import time
import uuid

from experiment.data import load_examples
from experiment.protocol import PAPER_EVALUATION_SOURCE, PAPER_EVALUATION_SOURCES, saved_selection_source
from experiment.reflection import LEGACY_POLICY_PARSER
from experiment.progress import event, monitor_run
from experiment.run import ROOT, fingerprint, write_json
from experiment.tracking import log_metrics, track_run
from experiment.inference import settings as inference_settings, sampling_identity
from experiment.generations import generation_context
from experiment.summary import SummaryOutputError, render_plus_instruction
from experiment.scoring import LEGACY_REWARD_ARITHMETIC, pair_preference_scores


def read_json(path):
    return json.loads(path.read_text())


def default_evaluation_output(root):
    output = root / "outputs/uf-p2-evaluation"
    legacy = root / "outputs/uf-p2-official-test"
    if not output.exists() and (legacy / "plan.json").is_file():
        return legacy
    return output


def read_final_predictions(run, last):
    """Read the final draw shared by scoring, collection, and paper figures."""
    original = read_json(run / f"evaluation-{last}.json")
    published = read_json(run / "test-predictions.json")
    if original != published:
        raise ValueError(f"Final evaluation and test predictions differ: {run}")
    return published


def selection_metadata(config, split, metrics=None):
    """Require consistent training-only selection evidence in saved artifacts."""
    source = saved_selection_source(config)
    sources = [("config", config), ("split", split)]
    if metrics is not None:
        sources.append(("metrics", metrics))
    for name, value in sources:
        if (value.get("test_used_for_selection", False) is not False
                or "selection_source" in value and value["selection_source"] != source
                or source == "rollout" and value.get("selection_source") != "rollout"):
            raise ValueError(f"Conflicting selection source in {name}")
        if source == "rollout":
            if value.get("evaluation_source", PAPER_EVALUATION_SOURCE) not in PAPER_EVALUATION_SOURCES:
                raise ValueError(f"Conflicting evaluation source in {name}")
            pair = config.get("evaluation_pair", "reward")
            if value.get("evaluation_pair", pair) != pair:
                raise ValueError(f"Conflicting evaluation pair in {name}")
    return {"selection_source": source, "result_role": "final_checkpoint_evaluation"}


def summary_task_identity(config):
    """Keep legacy and fixed-task prompts distinct in reports and caches."""
    version = config.get("summary_task_version", "legacy")
    return {"summary_task_version": version,
            "plus_actor_postprocessing": config.get("plus_actor_postprocessing", False),
            "summary_extraction": config.get("summary_extraction", "completion"),
            "summary_task_template": render_plus_instruction("", version)}


def prediction_metrics(predictions, objective, scored_pair):
    return {
        "examples": len(predictions), "scored_pair": scored_pair,
        "accuracy": statistics.mean(row["accuracy"] for row in predictions),
        "mean_preference_probability": statistics.mean(row["probability"] for row in predictions),
        "mean_log_preference_probability": statistics.mean(row["log_probability"] for row in predictions),
        "search_objective": objective,
        "mean_objective_score": statistics.mean(row["search_score"] for row in predictions),
    }


def verify_metric(actual, expected, context):
    if (type(expected) not in (int, float) or not math.isfinite(expected)
            or not math.isclose(actual, expected, rel_tol=0.0, abs_tol=1e-6)):
        raise ValueError(f"Saved evaluation differs: {context}")


def checkpoint_artifacts(directory):
    """Bind cached verification to checkpoint bytes, including tokenizer/config.

    The tensor fingerprint in metrics identifies the expected parameters; it
    cannot establish that the saved checkpoint files still contain them.
    """
    files = sorted(path for path in directory.rglob("*") if path.is_file())
    if not files:
        raise ValueError(f"Missing saved checkpoint artifacts: {directory}")
    return {path.relative_to(directory).as_posix(): fingerprint(path) for path in files}


def validated_predictions(config, examples, predictions):
    """Check saved predictions against ordered examples and scores from their rewards.

    Old runs did not label their target pair, and retain reward-pair semantics.
    Explicit target configurations must agree with each saved row; this verifier
    never silently converts historical reward targets to eval targets.
    """
    if [row.get("example_id") for row in predictions] != [row.example_id for row in examples]:
        raise ValueError("Saved final predictions must cover every evaluation row in order")
    pair = config.get("evaluation_pair", "reward")
    if pair not in {"reward", "eval"}:
        raise ValueError(f"Unknown saved evaluation pair: {pair}")
    objective = config.get("search_objective", "probability")
    normalized = []
    for row in predictions:
        context = row["example_id"]
        if (row.get("scored_pair", "reward") != pair
                or ("evaluation_pair" in config and "scored_pair" not in row)):
            raise ValueError(f"Saved evaluation target differs: {context}")
        if not isinstance(row.get("summary"), str):
            raise ValueError(f"Saved evaluation summary is invalid: {context}")
        chosen, rejected = row["chosen_reward"], row["rejected_reward"]
        if any(type(value) not in (int, float) or not math.isfinite(value) for value in (chosen, rejected)):
            raise ValueError(f"Saved evaluation rewards are invalid: {context}")
        margin = chosen - rejected
        calculated = pair_preference_scores(chosen, rejected, objective,
                                            config.get("reward_arithmetic", LEGACY_REWARD_ARITHMETIC))
        if type(row.get("accuracy")) not in (int, float) or row["accuracy"] != calculated["accuracy"]:
            raise ValueError(f"Saved evaluation differs: {context}/accuracy")
        verify_metric(calculated["probability"], row["probability"], f"{context}/probability")
        for key, value in {"margin": margin, **calculated}.items():
            if key in row:
                if isinstance(value, str):
                    if row[key] != value:
                        raise ValueError(f"Saved evaluation differs: {context}/{key}")
                else:
                    verify_metric(value, row[key], f"{context}/{key}")
        normalized.append({**row, "scored_pair": pair, "margin": margin, **calculated})
    return normalized


def validate_evaluation_source(config, aggregate):
    selection = saved_selection_source(config)
    if (any(aggregate.get(key, False) is not False for key in ("used_for_selection", "test_used_for_selection"))
            or aggregate.get("evaluation_source", PAPER_EVALUATION_SOURCE) not in PAPER_EVALUATION_SOURCES
            or aggregate.get("selection_source", selection) != selection):
        raise ValueError("Saved final evaluation has conflicting selection or evaluation source metadata")


def validate_paper_evaluation(config, examples, predictions, aggregates):
    """Check the final draw and each aggregate that reports it."""
    normalized = validated_predictions(config, examples, predictions)
    measured = prediction_metrics(normalized, config.get("search_objective", "probability"),
                                  config.get("evaluation_pair", "reward"))
    for aggregate in aggregates:
        validate_evaluation_source(config, aggregate)
        if aggregate.get("examples") != len(examples):
            raise ValueError("Saved evaluation aggregate has the wrong example count")
        for key in ("accuracy", "mean_preference_probability"):
            verify_metric(measured[key], aggregate[key], f"aggregate/{key}")
        for key, value in measured.items():
            if key in aggregate:
                if isinstance(value, str):
                    if aggregate[key] != value:
                        raise ValueError(f"Saved evaluation aggregate differs: {key}")
                else:
                    verify_metric(value, aggregate[key], f"aggregate/{key}")
    return normalized


def comparison_metadata(run, config, split):
    """Describe the training condition independently of its output directory."""
    epochs = config.get("epochs", 1)
    recipe = {key: config.get(key) for key in ("batch_size", "learning_rate", "rounds")}
    paper = config.get("protocol") == "plus-paper"
    recipe.update(epochs=epochs, warmup_epochs=0 if paper else config.get("warmup_epochs", epochs),
                  rm_scheduler=config.get("rm_scheduler", "constant"))
    if recipe["warmup_epochs"] is None:
        recipe["warmup_epochs"] = epochs
    protocol = dict(recipe)
    if config.get("reward_padding_side", "left") != "left":
        protocol["reward_padding_side"] = config["reward_padding_side"]
    protocol.update(protocol=config.get("protocol", "development"),
                    rollout_batch_size=config.get("rollout_batch_size", 0),
                    evaluation_pair=config.get("evaluation_pair", "reward"),
                    selection_source=saved_selection_source(config))
    protocol.update({key: config.get(key) for key in (
        "dataset", "reward_model", "summarizer", "max_input_tokens", "max_reward_tokens",
        "summary_tokens", "device",
    )})
    protocol["deterministic"] = config.get("deterministic", True)
    protocol.update(inference_settings(config))
    protocol.update(summary_task_identity(config))
    protocol["reward_arithmetic"] = config.get("reward_arithmetic", LEGACY_REWARD_ARITHMETIC)
    protocol["summary_memoization"] = config.get("summary_memoization", True)
    protocol["history_bundle_sha256"] = split.get("history", {}).get("sha256")
    for key in ("train_source_sha256", "test_source_sha256"):
        protocol[key] = split.get(key)
    for key in ("train_ids", "validation_ids"):
        protocol[key + "_sha256"] = (
            hashlib.sha256(json.dumps(split[key]).encode()).hexdigest() if key in split else None
        )
    seed_path = run / "seed-instruction.txt"
    protocol["seed_instruction_sha256"] = (
        hashlib.sha256(seed_path.read_text().strip().encode()).hexdigest() if seed_path.exists() else None
    )
    search = {}
    if config["method"] == "gepa":
        search = {"reflection_minibatch_size": config.get("reflection_minibatch_size", 1),
                  "reflection_tokens": config.get("reflection_tokens", 1024),
                  "max_metric_calls": config.get("max_metric_calls"),
                  "max_proposals": config.get("max_proposals", 0)}
        # Keep explicit historical no-CoT results distinct without emitting the
        # retired setting for current runs or their saved scratchpad equivalents.
        if config.get("reflection_mode", "scratchpad") != "scratchpad":
            search["reflection_mode"] = config["reflection_mode"]
        search["search_objective"] = config.get("search_objective", "probability")
        search["reflection_policy_parser"] = config.get("reflection_policy_parser", LEGACY_POLICY_PARSER)
        for kind in ("template", "system"):
            key = f"reflection_{kind}_sha256"
            prompt = run / f"reflection-{kind}.txt"
            if prompt.is_file():
                search[key] = hashlib.sha256(prompt.read_text().strip().encode()).hexdigest()
                if key in config and config[key] != search[key]:
                    raise ValueError(f"Saved reflection {kind} differs from the run configuration")
            elif key in config:
                search[key] = config[key]
    return {"rm_recipe": recipe, "comparison_protocol": protocol, "search_condition": search,
            **selection_metadata(config, split)}


class CachedSummarizer:
    """Load a scoring backend, with disk reuse only for legacy scoring recipes."""

    def __init__(self, config, directory, device):
        self.config, self.device = config, device
        self.summary_task_version = config.get("summary_task_version", "legacy")
        self.summary_protocol = "plus" if config.get("protocol") == "plus-paper" else "fixed"
        self.backend = None
        generation = inference_settings(config)
        self.summary_batch_size = generation["summary_batch_size"] if generation["generation_backend"] == "vllm" else 1
        self.memoize = config.get("summary_memoization", True)
        self.directory = directory
        if not self.memoize:
            return
        identity = {key: config[key] for key in ("summarizer", "max_input_tokens", "summary_tokens")}
        identity.update(generation)
        identity["sampling"] = sampling_identity(config)
        identity.update(summary_task_identity(config))
        identity["runtime"] = generation_runtime_identity(config, device)
        identity["summary_protocol"] = self.summary_protocol
        identity["summary_source_sha256"] = fingerprint(ROOT / "experiment/summary.py")
        identity["model_source_sha256"] = fingerprint(ROOT / "experiment/models.py")
        identity["inference_source_sha256"] = fingerprint(Path(__file__).with_name("inference.py"))
        if generation["generation_backend"] == "vllm":
            identity["vllm_source_sha256"] = fingerprint(Path(__file__).with_name("vllm_backend.py"))
            identity["vllm_worker_source_sha256"] = fingerprint(Path(__file__).with_name("vllm_worker.py"))
            identity["vllm_requirements_sha256"] = fingerprint(ROOT / "requirements-vllm.txt")
        key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
        directory.mkdir(exist_ok=True)
        self.path = directory / f"{key}.jsonl"
        self.cache = {}
        if self.path.exists():
            self._read_records()

    def _read_records(self):
        """Load complete records; drop only an unterminated final record from an interrupted append.

        Every append ends its record with a newline, so bytes after the last newline are a torn
        write. A malformed complete record still fails instead of being skipped.
        """
        data = self.path.read_bytes()
        complete = data[:data.rfind(b"\n") + 1]
        for number, line in enumerate(complete.decode().splitlines(), start=1):
            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"Malformed summary cache record {number} in {self.path}") from error
            self.cache[row["key"]] = row["summary"]
        if len(complete) < len(data):
            with self.path.open("r+b") as handle:
                handle.truncate(len(complete))
            event("summaries", "Dropped an incomplete final summary-cache record",
                  path=str(self.path), dropped_bytes=len(data) - len(complete))

    def summarize(self, history_messages, instruction):
        if not self.memoize:
            self._load()
            return self.backend.summarize(history_messages, instruction)
        value = json.dumps([history_messages, instruction], sort_keys=True, ensure_ascii=False)
        key = hashlib.sha256(value.encode()).hexdigest()
        if key not in self.cache:
            self._load()
            summary = self.backend.summarize(history_messages, instruction)
            with self.path.open("a") as handle:
                handle.write(json.dumps({"key": key, "summary": summary}) + "\n")
            self.cache[key] = summary
        return self.cache[key]

    def _load(self):
        if self.backend is None:
            from experiment.models import load_frozen_lm

            self.backend = load_frozen_lm(dict(self.config, device=self.device),
                                          output=self.directory if self.memoize else self.directory.parent)

    def summarize_batch(self, histories, instruction, *, contexts):
        if not self.memoize:
            self._load()
            if hasattr(self.backend, "summarize_batch"):
                return self.backend.summarize_batch(histories, instruction, contexts=contexts)
            values = []
            for history, context in zip(histories, contexts, strict=True):
                with generation_context(**context):
                    values.append(self.backend.summarize(history, instruction))
            return values
        keys = [hashlib.sha256(json.dumps([history, instruction], sort_keys=True,
                                         ensure_ascii=False).encode()).hexdigest() for history in histories]
        missing = [i for i, key in enumerate(keys) if key not in self.cache]
        failures = {}
        if missing:
            self._load()
            if hasattr(self.backend, "summarize_batch"):
                values = self.backend.summarize_batch([histories[i] for i in missing], instruction,
                                                      contexts=[contexts[i] for i in missing])
            else:
                values = []
                for i in missing:
                    with generation_context(**contexts[i]):
                        values.append(self.backend.summarize(histories[i], instruction))
            with self.path.open("a") as handle:
                for i, value in zip(missing, values, strict=True):
                    if isinstance(value, SummaryOutputError):
                        failures[keys[i]] = value
                    else:
                        self.cache[keys[i]] = value
                        handle.write(json.dumps({"key": keys[i], "summary": value}) + "\n")
        return [failures[key] if key in failures else self.cache[key] for key in keys]

    def close(self):
        if self.backend is not None and hasattr(self.backend, "close"):
            self.backend.close()
        self.backend = None


def generation_runtime_identity(config, device):
    """Use actual cached model/runtime identities without loading model weights.

    Mutable local directories and missing worker environments cannot establish
    reusable generation provenance; isolate those caches to this instance.
    """
    from experiment.models import local_model_path

    try:
        model = local_model_path(config["summarizer"])
    except FileNotFoundError:
        model = None
    revision = model.name if model is not None and model.parent.name == "snapshots" else None
    identity = {"device": device, "model_revision": revision, "model_path": str(model) if model else None,
                "packages": sorted([dist.metadata.get("Name", ""), dist.version] for dist in metadata.distributions())}
    if revision is None:
        identity["unverified_model_instance"] = uuid.uuid4().hex
    generation = inference_settings(config)
    if generation["generation_backend"] == "vllm":
        interpreter = Path(generation["vllm_python"])
        if not interpreter.is_absolute():
            interpreter = ROOT / interpreter
        packages = sorted(interpreter.parent.parent.glob("lib/python*/site-packages"))
        identity["worker_packages"] = sorted(
            [dist.metadata.get("Name", ""), dist.version]
            for dist in metadata.distributions(path=[str(path) for path in packages])
        )
        if not interpreter.is_file() or not identity["worker_packages"]:
            identity["unverified_worker_instance"] = uuid.uuid4().hex
    return identity


def aggregate(output, records):
    groups = {}
    for record in records:
        source = record.get("selection_source")
        protocol = record.get("comparison_protocol")
        if source not in {"rollout", "validation"}:
            raise ValueError("Missing or unsupported selection source in result")
        if protocol is not None and source != saved_selection_source(protocol):
            raise ValueError("Conflicting selection source in result")
        condition = json.dumps([record.get("comparison_protocol"), record.get("search_condition")], sort_keys=True)
        key = (record["batch"], record["method"], condition)
        group = groups.setdefault(key, [])
        if any(row["seed"] == record["seed"] for row in group):
            raise ValueError(f"Duplicate seed {record['seed']} within one condition: {record['batch']}/{record['method']}")
        group.append(record)
    means = []
    for (batch, method, condition), group in groups.items():
        values = [row["accuracy"] for row in group]
        means.append({"batch": batch, "method": method, "seeds": len(values),
                      "condition_sha256": hashlib.sha256(condition.encode()).hexdigest(),
                      "rm_recipe": group[0].get("rm_recipe"),
                      "search_condition": group[0].get("search_condition"),
                      "mean_accuracy": statistics.mean(values),
                      "sample_sd_accuracy": statistics.stdev(values) if len(values) > 1 else None})
    paired, incompatible = [], []
    for record in records:
        if record["method"] != "gepa":
            continue
        for fixed in (row for row in records if row["batch"] == record["batch"]
                      and row["seed"] == record["seed"] and row["method"] == "fixed"):
            comparison = {"batch": record["batch"], "seed": record["seed"],
                          "gepa_run": record["run"], "fixed_run": fixed["run"]}
            left, right = record.get("comparison_protocol"), fixed.get("comparison_protocol")
            differences = (["comparison_protocol_missing"] if left is None or right is None else
                           [key for key in sorted(left.keys() | right.keys()) if left.get(key) != right.get(key)])
            if differences:
                incompatible.append({**comparison, "differing_fields": differences})
            else:
                paired.append({**comparison, "gepa_minus_fixed_pp": 100 * (record["accuracy"] - fixed["accuracy"])})
    result = {"stage": "checkpoint_evaluation", "checkpoint_selection": "Saved final checkpoint and instruction",
              "runs": records, "summary": means, "paired_gepa_minus_fixed": paired,
              "incompatible_comparisons": incompatible}
    write_json(output / "results.json", result)
    if records:
        with (output / "results.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(dict.fromkeys(key for row in records for key in row)))
            writer.writeheader()
            writer.writerows(records)


def score_run(run, output, summarizers, device):
    destination = output / run.parent.name / run.name
    # Reusing an existing score is not a new evaluation or a historical import.
    if (destination / "metrics.json").is_file():
        return _score_run(run, output, summarizers, device)
    config = read_json(run / "config.json")
    destination.mkdir(parents=True, exist_ok=True)
    config = {**config, "source_run": str(run), "evaluation_device": device}
    with track_run(destination, config, kind="checkpoint_evaluation"):
        result = _score_run(run, output, summarizers, device)
        log_metrics("test", {key: result[key] for key in (
            "test_examples", "correct", "accuracy", "mean_preference_probability", "elapsed_seconds",
            "mean_log_preference_probability", "mean_objective_score",
        ) if key in result})
        return result


def _score_run(run, output, summarizers, device):
    import torch
    from experiment.adapter import SummaryAdapter
    from experiment.models import RewardModel

    config, metrics = read_json(run / "config.json"), read_json(run / "metrics.json")
    if read_json(run / "status.json").get("state") != "complete" or "elapsed_seconds" not in metrics:
        raise ValueError(f"Run is not complete: {run}")
    if len(metrics["rounds"]) != config["rounds"]:
        raise ValueError(f"Missing training rounds: {run}")
    split = read_json(run / "split.json")
    selection = selection_metadata(config, split, metrics)
    comparison = comparison_metadata(run, config, split)
    test_path = ROOT / "data/upstream/data" / config["dataset"] / "test.jsonl"
    if fingerprint(test_path) != split["test_source_sha256"]:
        raise ValueError(f"Evaluation source changed since training: {run}")
    examples = load_examples(test_path, config["dataset"])
    from experiment.history import saved_history_bundle

    bundle = saved_history_bundle(run, split)
    if config.get("history_bundle") and bundle is None:
        raise ValueError(f"Expanded-history run is missing its saved history bundle: {run}")
    if bundle is not None:
        examples = bundle.apply(examples)
    if len(examples) != split["released_test_rows"]:
        raise ValueError("Test row count differs; no test rows may be dropped")
    paper = config.get("protocol") == "plus-paper"
    saved_predictions = None
    if paper:
        if (any("evaluation" in row for row in metrics["rounds"][:-1])
                or any((run / f"evaluation-{index}.json").exists() for index in range(config["rounds"] - 1))):
            raise ValueError("Expected final scoring after the last update")
        final_path = run / f"evaluation-{config['rounds'] - 1}.json"
        saved_predictions = validate_paper_evaluation(
            config, examples, read_final_predictions(run, config["rounds"] - 1),
            [metrics["rounds"][-1]["evaluation"], metrics["test"]],
        )
    instruction = (run / "selected-instruction.txt").read_text().strip()
    final_instruction = run / f"instruction-{config['rounds'] - 1}.txt"
    if (paper or final_instruction.is_file()) and final_instruction.read_text().strip() != instruction:
        raise ValueError("Selected instruction differs from the saved final-round instruction")
    destination = output / run.parent.name / run.name
    destination.mkdir(parents=True, exist_ok=True)
    record_identity = {
        "batch": run.parent.name, "run": run.name, "method": config["method"], "seed": config["seed"],
        "train_examples": len(split["train_ids"]), "test_examples": len(examples),
        "checkpoint_verified": True, "validation_replay_verified": not paper,
    }
    if paper:
        record_identity.update(evaluation_mode="saved_summary_replay", replayed_examples=len(examples))
    identity = {"run": str(run), "config_sha256": fingerprint(run / "config.json"),
                "test_source_sha256": split["test_source_sha256"],
                "instruction_sha256": fingerprint(run / "selected-instruction.txt"),
                "reward_parameter_sha256": metrics["rounds"][-1]["rm_train"]["parameter_sha256"],
                "checkpoint_artifacts_sha256": checkpoint_artifacts(run / "reward-model"),
                "device": device,
                "source_sha256": {name: fingerprint(ROOT / "experiment" / name)
                                  for name in ("test_scores.py", "models.py", "summary.py", "adapter.py", "scoring.py", "data.py")}}
    if paper:
        identity.update(saved_evaluation_sha256=fingerprint(final_path), metrics_sha256=fingerprint(run / "metrics.json"),
                        evaluation_mode="saved_summary_replay")
    else:
        identity["validation_sha256"] = fingerprint(run / f"validation-{config['rounds'] - 1}.json")
        identity["train_source_sha256"] = fingerprint(test_path.with_name("train.jsonl"))
        if "train_source_sha256" in split and split["train_source_sha256"] != identity["train_source_sha256"]:
            raise ValueError(f"Training source changed since validation: {run}")
    identity["split_sha256"] = fingerprint(run / "split.json")
    if bundle is not None:
        identity["history_bundle_sha256"] = split["history"]["sha256"]
        identity["source_sha256"]["history.py"] = fingerprint(ROOT / "experiment/history.py")
    manifest = destination / "provenance.json"
    results = destination / "metrics.json"
    if manifest.exists():
        if read_json(manifest) != identity:
            raise ValueError(f"Evaluation inputs changed: {destination}")
    elif results.exists() or (destination / "predictions.jsonl").exists():
        raise ValueError(f"Cached evaluation is missing its original provenance: {destination}")
    else:
        write_json(manifest, identity)
    if results.exists():
        saved = read_json(results)
        for key, value in record_identity.items():
            if type(saved.get(key)) is not type(value) or saved[key] != value:
                raise ValueError(f"Cached evaluation differs from the run: {key}")
        predictions = read_json(destination / "test-predictions.json")
        aggregates = [dict(saved, examples=saved["test_examples"])]
        if paper:
            aggregates.append(metrics["test"])
        cached = validate_paper_evaluation(config, examples, predictions, aggregates)
        if type(saved.get("correct")) is not int or saved["correct"] != sum(row["accuracy"] for row in cached):
            raise ValueError("Cached correct count differs from the saved predictions")
        if paper:
            if any(row["summary"] != original["summary"] for row, original in zip(cached, saved_predictions, strict=True)):
                raise ValueError("Cached evaluation summaries differ from the saved final draw")
            for row, original in zip(cached, saved_predictions, strict=True):
                for key in ("chosen_reward", "rejected_reward", "margin", "accuracy"):
                    verify_metric(row[key], original[key], f"cached/{row['example_id']}/{key}")
        return {**saved, **comparison, **selection}

    started = time.monotonic()
    event("test", "Loading final checkpoint", run=str(run), examples=len(examples))
    torch.use_deterministic_algorithms(config.get("deterministic", True))
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = config.get("deterministic", True)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    reward = RewardModel(str(run / "reward-model"), device=device,
                         max_length=config["max_reward_tokens"], init_value_head=False,
                         padding_side=config.get("reward_padding_side", "left"),
                         reward_arithmetic=config.get("reward_arithmetic", LEGACY_REWARD_ARITHMETIC))
    reward.model.requires_grad_(False)
    actual = reward.parameter_fingerprint()
    if actual != identity["reward_parameter_sha256"]:
        raise ValueError(f"Reloaded checkpoint differs from saved final weights: {run}")

    if paper:
        # These are the exact summaries saved by the final evaluation.
        # Sampling them again would measure a different draw, even with one seed.
        predictions = []
        objective = config.get("search_objective", "probability")
        scored_pair = config.get("evaluation_pair", "reward")
        for example, original in zip(examples, saved_predictions, strict=True):
            pair = example.eval_pair if scored_pair == "eval" else example.reward_pair
            chosen, rejected = reward.score(original["summary"] if config["method"] != "none" else None,
                                            pair.prompt, pair.chosen, pair.rejected)
            for name, value in (("chosen_reward", chosen), ("rejected_reward", rejected), ("margin", chosen - rejected)):
                verify_metric(value, original[name], f"checkpoint/{example.example_id}/{name}")
            scores = pair_preference_scores(chosen, rejected, objective,
                                            config.get("reward_arithmetic", LEGACY_REWARD_ARITHMETIC))
            if scores["accuracy"] != original["accuracy"]:
                raise ValueError(f"Reloaded checkpoint changes the saved ranking: {example.example_id}")
            predictions.append({**original, "chosen_reward": chosen, "rejected_reward": rejected,
                                "margin": chosen - rejected, **scores})
            if len(predictions) % 100 == 0 or len(predictions) == len(examples):
                event("test.progress", "Replaying saved final summaries", run=run.name,
                      completed=len(predictions), total=len(examples))
        validate_paper_evaluation(config, examples, predictions, [metrics["test"]])
        measured = prediction_metrics(predictions, objective, scored_pair)
        measured.pop("examples")
        record = {**record_identity,
                  "correct": sum(int(row["accuracy"]) for row in predictions), **measured,
                  "elapsed_seconds": time.monotonic() - started,
                  **comparison, **selection}
        write_json(destination / "test-predictions.json", predictions)
        write_json(destination / "metrics.json", record)
        event("test.result", "Saved final evaluation verified", **record)
        del reward
        gc.collect()
        if device == "cuda":
            torch.cuda.empty_cache()
        return record

    # Development runs replay a sample of their training-holdout predictions.
    validation = read_json(run / f"validation-{config['rounds'] - 1}.json")[:5]
    if not validation:
        raise ValueError(f"Missing validation predictions to replay: {run}")
    train_rows = {e.example_id: e for e in load_examples(test_path.with_name("train.jsonl"), config["dataset"])}
    if bundle is not None:
        replay_rows = bundle.apply([train_rows[row["example_id"]] for row in validation])
        train_rows.update({row.example_id: row for row in replay_rows})
    for row in validation:
        example = train_rows[row["example_id"]]
        pair = example.reward_pair
        scores = reward.score(row["summary"] if config["method"] != "none" else None,
                              pair.prompt, pair.chosen, pair.rejected)
        for key, actual in zip(("chosen_reward", "rejected_reward"), scores, strict=True):
            verify_metric(actual, row[key], f"validation/{row['example_id']}/{key}")

    summarizer = None
    if config["method"] != "none":
        key = (config.get("summary_memoization", True), tuple(config[k] for k in ("summarizer", "max_input_tokens", "summary_tokens")),
               tuple(sorted(inference_settings(config).items())), config.get("protocol", "development"),
               tuple(sorted(sampling_identity(config).items())),
               tuple(sorted(summary_task_identity(config).items())))
        if key not in summarizers:
            summarizers[key] = CachedSummarizer(config, output / "summary-cache", device)
        summarizer = summarizers[key]
        for row in validation[:2] if config.get("summary_memoization", True) else ():
            history = train_rows[row["example_id"]].history_messages
            if summarizer.summarize(history, instruction) != row["summary"]:
                raise ValueError(f"Summary generation changed since training: {run}, {row['example_id']}")
    del train_rows
    event("test.verify", "Checkpoint and saved validation predictions verified", run=run.name)
    adapter = SummaryAdapter(summarizer, reward, use_summary=config["method"] != "none",
                             memoize_summaries=config.get("summary_memoization", True),
                             reward_arithmetic=config.get("reward_arithmetic", LEGACY_REWARD_ARITHMETIC),
                             search_objective=config.get("search_objective", "probability"),
                             eval_pair_ids=[row.example_id for row in examples]
                             if config.get("evaluation_pair") == "eval" else ())
    partial = destination / "predictions.jsonl"
    with partial.open("a+b") as handle:
        handle.seek(0)
        predictions = []
        for line in handle:
            if not line.endswith(b"\n"):
                handle.truncate(handle.tell() - len(line))
                break
            predictions.append(json.loads(line))
        predictions = validated_predictions(config, examples[:len(predictions)], predictions)
        size = getattr(summarizer, "summary_batch_size", 1)
        for start in range(len(predictions), len(examples), size):
            result = adapter.evaluate(examples[start:start + size], {"summary_instructions": instruction})
            for prediction in result.outputs:
                predictions.append(prediction)
                handle.write((json.dumps(prediction) + "\n").encode())
                handle.flush()
                if len(predictions) % 100 == 0 or len(predictions) == len(examples):
                    event("test.progress", "Scoring preference pairs", batch=run.parent.name, run=run.name,
                          completed=len(predictions), total=len(examples))
    write_json(destination / "test-predictions.json", predictions)
    record = {**record_identity,
              "correct": sum(int(p["accuracy"]) for p in predictions),
              "accuracy": statistics.mean(p["accuracy"] for p in predictions),
              "mean_preference_probability": statistics.mean(p["probability"] for p in predictions),
              "mean_log_preference_probability": statistics.mean(p["log_probability"] for p in predictions),
              "search_objective": adapter.search_objective,
              "mean_objective_score": statistics.mean(p["search_score"] for p in predictions),
              "elapsed_seconds": time.monotonic() - started}
    record.update(comparison)
    record.update(selection)
    write_json(destination / "metrics.json", record)
    event("test.result", "Checkpoint evaluation complete", **record)
    del adapter, reward
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()
    return record


def completed_comparisons(outputs):
    """Find completed fixed/GEPA pairs, including an optional no-summary control."""
    runs = []
    for batch in sorted(outputs.glob("uf-p2-results-*"), reverse=True):
        if not (batch / "plan.json").exists():
            continue
        complete = {}
        for spec in read_json(batch / "plan.json")["runs"]:
            if spec["stage"] != "measurement":
                continue
            run = batch / spec["name"]
            status = run / "status.json"
            if status.exists() and read_json(status).get("state") == "complete":
                key = (spec["config"]["seed"], spec["config"]["method"])
                if key in complete:
                    raise ValueError(f"Duplicate completed method/seed in batch plan: {batch}, {key}")
                complete[key] = run
        for seed in sorted({key[0] for key in complete}):
            if all((seed, method) in complete for method in ("fixed", "gepa")):
                runs.extend(complete[(seed, method)] for method in ("none", "fixed", "gepa")
                            if (seed, method) in complete)
    return runs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="*", type=Path,
                        help="Completed run directories; default: all completed matched batch comparisons.")
    parser.add_argument("--output", type=Path, default=default_evaluation_output(ROOT),
                        help="Separate evaluation directory; rerun to resume the saved evaluation plan.")
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    args = parser.parse_args()
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    output = args.output.resolve()
    if args.runs:
        runs = [run.resolve() for run in args.runs]
    elif (output / "plan.json").exists():
        runs = [Path(path) for path in read_json(output / "plan.json")["runs"]]
    else:
        runs = completed_comparisons(ROOT / "outputs")
    if not runs:
        raise ValueError("No completed matched comparisons found; supply completed run directories explicitly")
    # Protect the source status/log and the run-specific scoring artifacts.
    # Resolve symlinks before creating anything inside the evaluation tree.
    runs = [run.resolve() for run in runs]
    destinations = [(output / run.parent.name / run.name).resolve() for run in runs]
    if any(path.is_relative_to(run) for path in (output, *destinations) for run in runs):
        parser.error("Choose an evaluation output separate from every source run")
    if len(set(destinations)) != len(destinations):
        parser.error("Selected runs map to the same evaluation directory")
    plan = {"runs": [str(run) for run in runs], "device": args.device}
    if (output / "plan.json").exists() and read_json(output / "plan.json") != plan:
        raise ValueError("Use the original run list when resuming an evaluation directory")
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "plan.json", plan)
    with monitor_run(output):
        records, summarizers = [], {}
        try:
            for run in runs:
                # Only one inference worker should reserve GPU memory at a time.
                records.append(score_run(run, output, summarizers, args.device))
                aggregate(output, records)
                for summarizer in summarizers.values():
                    summarizer.close()
            print(json.dumps(read_json(output / "results.json"), indent=2), flush=True)
        finally:
            for summarizer in summarizers.values():
                summarizer.close()


if __name__ == "__main__":
    main()
