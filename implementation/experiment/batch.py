"""Run and collect matched UF-P2 comparisons on training and validation splits."""

import argparse
import csv
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import shlex
import statistics
import subprocess
import sys

from experiment.prompts import read_prompt0
from experiment.cot_smoke import check_smoke
from experiment.batch_control import PlannedBatchStop, STOP_EXIT_CODE, check_batch_stop
from experiment.inference import add_arguments as add_inference_arguments, overrides, settings as inference_settings
from experiment.reflection import final_policy_block
from experiment.scoring import DEFAULT_SEARCH_OBJECTIVE, LEGACY_REWARD_ARITHMETIC, SEARCH_OBJECTIVES, pair_preference_scores

ROOT = Path(__file__).resolve().parents[1]
METHODS = ("fixed", "gepa")
SEEDS = (42,)


class BatchError(RuntimeError):
    pass


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def read_json(path):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError) as error:
        raise BatchError(f"Missing or invalid artifact: {path}") from error


def make_plan(output, *, train_limit=1024, validation_limit=256, rounds=2, max_metric_calls=2048, prompt0=None,
              reflection_tokens=None, reflection_minibatch_size=1,
              batch_size=128, rm_scheduler="plus", methods=METHODS, seeds=SEEDS, generation=None,
              search_objective=DEFAULT_SEARCH_OBJECTIVE):
    methods, seeds = tuple(methods), tuple(seeds)
    if (len(methods) != len(set(methods)) or not {"fixed", "gepa"} <= set(methods)
            or not set(methods) <= {"none", "fixed", "gepa"}):
        raise ValueError("Methods must include fixed and gepa, with none as an optional control")
    if (not seeds or any(type(seed) is not int or not 0 <= seed < 2**32 for seed in seeds)
            or len(seeds) != len(set(seeds))):
        raise ValueError("Seeds must be distinct integers between 0 and 2**32 - 1")
    if min(train_limit, validation_limit, rounds) < 1:
        raise ValueError("Training/validation limits and rounds must be positive")
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("batch_size must be a positive integer")
    if rm_scheduler not in {"constant", "plus"}:
        raise ValueError("rm_scheduler must be constant or plus")
    if search_objective not in SEARCH_OBJECTIVES:
        raise ValueError("Unknown search objective")
    if reflection_tokens is None:
        reflection_tokens = 2048
    if not isinstance(reflection_tokens, int) or isinstance(reflection_tokens, bool) or reflection_tokens < 1:
        raise ValueError("reflection_tokens must be a positive integer")
    if type(reflection_minibatch_size) is not int or reflection_minibatch_size < 1:
        raise ValueError("reflection_minibatch_size must be a positive integer")
    if reflection_minibatch_size > train_limit:
        raise ValueError("reflection_minibatch_size cannot exceed the training limit")
    if max_metric_calls < 2 * validation_limit + 2 * reflection_minibatch_size:
        raise ValueError("Metric budget must cover initial validation and at least one fully validated proposal")
    shared = {
        "dataset": "uf-p-2", "split_seed": 42, "validation_fraction": 0.1,
        "epochs": 1, "batch_size": batch_size, "learning_rate": 9e-6, "rm_scheduler": rm_scheduler,
        "max_input_tokens": 15360, "max_reward_tokens": 16384,
        "summary_tokens": 256, "reflection_tokens": reflection_tokens,
        "reflection_minibatch_size": reflection_minibatch_size,
        "search_objective": search_objective,
        "summarizer": "Qwen/Qwen2.5-3B-Instruct", "reward_model": "Qwen/Qwen2.5-0.5B-Instruct",
        "device": "cuda", "deterministic": True, "evaluate_test": False,
        "summary_cache": False, "summary_memoization": False,
        **inference_settings(generation or {}),
    }
    prompt_metadata = {}
    if prompt0 is not None:
        text = read_prompt0(prompt0)
        snapshot = (output / "prompt0.txt").resolve()
        snapshot.parent.mkdir(parents=True, exist_ok=True)
        snapshot.write_text(text + "\n", encoding="utf-8")
        shared["prompt0"] = str(snapshot)
        prompt_metadata = {"prompt0_text": text, "prompt0_source": str(Path(prompt0).expanduser().resolve())}
    runs = []

    def add(name, stage, method, seed, train, validation, n_rounds, budget):
        config = dict(shared, method=method, seed=seed, train_limit=train,
                      validation_limit=validation, rounds=n_rounds, max_metric_calls=budget,
                      output=str(output / name))
        runs.append({"name": name, "stage": stage, "config": config})

    # Every gate must actually update the RM beyond the scheduler's initial
    # zero-LR step. Keep fixed and GEPA gate protocols identical.
    gate_train = max(32, 2 * batch_size, reflection_minibatch_size)
    gate_budget = max(32, 16 + 2 * reflection_minibatch_size)
    add("gate-fixed-a", "repeatability", "fixed", 42, gate_train, 8, 1, gate_budget)
    add("gate-fixed-b", "repeatability", "fixed", 42, gate_train, 8, 1, gate_budget)
    add("gate-gepa", "gepa-validity", "gepa", 42, gate_train, 8, 1, gate_budget)
    for seed in seeds:
        for method in methods:
            add(f"{method}-{seed}", "measurement", method, seed, train_limit, validation_limit, rounds, max_metric_calls)
    return {
        "version": 1, "created_at": datetime.now(timezone.utc).isoformat(),
        "purpose": "Matched UF-P2 development results on the validation split.",
        "seeds": list(seeds), "methods": list(methods),
        "metric_budget_note": "GEPA's threshold may be crossed by an evaluation batch; actual calls are reported.",
        "runs": runs,
        **prompt_metadata,
    }


def run_command(config):
    if config.get("protocol", "development") != "development":
        raise ValueError("Development batches cannot execute plus-paper runs; use the final-run launcher")
    command = [sys.executable, "-m", "experiment.run", "--no-summary-cache"]
    require(config.get("reflection_mode", "scratchpad") == "scratchpad",
            "Direct/no-CoT execution was removed; start a new CoT batch instead of changing a saved plan")
    if "reflection_minibatch_size" not in config:
        command.extend(("--reflection-minibatch-size", "1"))
    if "rm_scheduler" not in config:
        command.extend(("--rm-scheduler", "constant"))
    if "summary_task_version" not in config:
        command.extend(("--summary-task-version", "legacy"))
    if "search_objective" not in config:
        command.extend(("--search-objective", "probability"))
    # Explicitly pass legacy limits so new CLI defaults do not silently retune
    # a saved plan when it is executed.
    for key, value in dict(config, **inference_settings(config)).items():
        if value is None or key in {"reflection_mode", "summary_cache", "summary_memoization",
                                    "summary_extraction", "reward_arithmetic"}:
            continue  # Resolved recipe fields and the retired CoT setting.
        if key == "evaluate_test":
            if value:
                raise BatchError("Development batches require validation-only scoring")
        elif key == "prepare_only":
            if value:
                command.append("--prepare-only")
        elif isinstance(value, bool):
            command.append("--" + ("" if value else "no-") + key.replace("_", "-"))
        else:
            command.extend(("--" + key.replace("_", "-"), str(value)))
    return command


def require(condition, message):
    if not condition:
        raise BatchError(message)


def require_hash(value, message):
    require(isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value), message)


def finite_numbers(value):
    if isinstance(value, float):
        return math.isfinite(value)
    if isinstance(value, dict):
        return all(finite_numbers(item) for item in value.values())
    if isinstance(value, list):
        return all(finite_numbers(item) for item in value)
    return True


def normalized_protocol(config):
    """Resolve omitted legacy settings without changing saved plans or records."""
    normalized = dict(config)
    normalized.update(inference_settings(config))
    if normalized.get("reflection_mode") == "scratchpad":
        normalized.pop("reflection_mode")
    normalized.setdefault("reflection_minibatch_size", 1)
    normalized.setdefault("rm_scheduler", "constant")
    normalized.setdefault("search_objective", "probability")
    if normalized.get("warmup_epochs") is None:
        normalized["warmup_epochs"] = normalized["epochs"]
    return normalized


def completed_run(spec):
    """Reject partial, mismatched, or invalid results before any aggregation."""
    path = Path(spec["config"]["output"])
    status = read_json(path / "status.json")
    require(status.get("state") == "complete", f"Run is not complete: {path}")
    config = read_json(path / "config.json")
    protocol = normalized_protocol(config)
    expected_protocol = normalized_protocol(spec["config"])
    require(protocol.get("reflection_mode") == expected_protocol.get("reflection_mode"),
            f"{path}: config mismatch for legacy reflection_mode")
    for key, expected in expected_protocol.items():
        actual = protocol.get(key)
        require(actual == expected, f"{path}: config mismatch for {key}")
    prompt0_text = None
    if config.get("prompt0"):
        prompt0_text = read_prompt0(path / "seed-instruction.txt")
        require(prompt0_text == read_prompt0(config["prompt0"]), f"{path}: initial prompt differs from batch prompt0")
    metrics = read_json(path / "metrics.json")
    split = read_json(path / "split.json")
    provenance = read_json(path / "provenance.json")
    require("test" not in metrics and not (path / "test-predictions.json").exists(), f"Unexpected test scoring: {path}")
    require(split.get("selection_source", "validation") == "validation", f"Selection source changed: {path}")
    train_count = len(split["train_ids"])
    validation_count = len(split["validation_ids"])
    require(train_count > 0 and (config["train_limit"] == 0 or train_count == config["train_limit"]),
            f"Training count differs: {path}")
    require(validation_count > 0 and (config["validation_limit"] == 0 or validation_count == config["validation_limit"]),
            f"Validation count differs: {path}")
    require(len(set(split["train_ids"])) == len(split["train_ids"]), f"Duplicate training IDs: {path}")
    require(len(set(split["validation_ids"])) == len(split["validation_ids"]), f"Duplicate validation IDs: {path}")
    require(not set(split["train_ids"]) & set(split["validation_ids"]), f"Training/validation ID overlap: {path}")
    require(all("/train/" in identity for identity in split["train_ids"] + split["validation_ids"]),
            f"Development splits require training-file row IDs in {path}")
    require_hash(provenance.get("reward_initial_sha256"), f"Initial RM hash missing: {path}")
    require(len(metrics["rounds"]) == config["rounds"], f"Round count differs: {path}")
    phases = [(metrics["warmup"], protocol["warmup_epochs"])] + [
        (row["rm_train"], config["epochs"]) for row in metrics["rounds"]
    ]
    for phase, epochs in phases:
        require_hash(phase.get("parameter_sha256"), f"Trained RM hash missing: {path}")
        require(phase["examples"] == train_count * epochs, f"RM example budget differs: {path}")
        expected_steps = math.ceil(train_count / config["batch_size"]) * epochs
        require(phase["optimizer_steps"] == expected_steps, f"RM update budget differs: {path}")
    if protocol["warmup_epochs"] == 0:
        require(metrics["warmup"]["parameter_sha256"] == provenance["reward_initial_sha256"],
                f"Untrained RM warmup hash differs from initialization: {path}")
    predictions = []
    for index, row in enumerate(metrics["rounds"]):
        values = read_json(path / f"validation-{index}.json")
        require([value["example_id"] for value in values] == split["validation_ids"], f"Prediction IDs differ: {path}")
        require(finite_numbers(values), f"Non-finite predictions: {path}")
        for value in values:
            require(value["accuracy"] == float(value["margin"] > 0), f"Accuracy/margin mismatch: {path}")
            require(0 <= value["probability"] <= 1, f"Invalid probability: {path}")
            require(math.isclose(value["margin"], value["chosen_reward"] - value["rejected_reward"], abs_tol=1e-12), f"Reward/margin mismatch: {path}")
            expected = pair_preference_scores(value["chosen_reward"], value["rejected_reward"],
                                              config.get("search_objective", "probability"),
                                              config.get("reward_arithmetic", LEGACY_REWARD_ARITHMETIC))
            require(math.isclose(value["probability"], expected["probability"], abs_tol=1e-12), f"Margin/probability mismatch: {path}")
            if "search_objective" in config:
                require(value.get("search_objective") == config["search_objective"], f"Prediction objective differs: {path}")
                for key in ("log_probability", "search_score"):
                    require(isinstance(value.get(key), (float, int)) and
                            math.isclose(value[key], expected[key], abs_tol=1e-12), f"Invalid {key}: {path}")
            require(bool(value["summary"].strip()) == (config["method"] != "none"), f"Invalid summary for condition: {path}")
            require(len(value["summary"].split()) <= 49, f"Summary exceeds the shared word limit: {path}")
        accuracy = sum(value["accuracy"] for value in values) / len(values)
        probability = statistics.mean(value["probability"] for value in values)
        require(row["validation"]["examples"] == len(values), f"Validation example count differs: {path}")
        require(math.isclose(row["validation"]["accuracy"], accuracy, abs_tol=1e-12), f"Validation accuracy differs: {path}")
        require(math.isclose(row["validation"]["mean_preference_probability"], probability, abs_tol=1e-12), f"Validation probability differs: {path}")
        if "search_objective" in config:
            require(row["validation"].get("search_objective") == config["search_objective"], f"Validation objective differs: {path}")
            for metric, key in (("mean_log_preference_probability", "log_probability"),
                                ("mean_objective_score", "search_score")):
                actual = row["validation"].get(metric)
                require(isinstance(actual, (float, int)) and
                        math.isclose(actual, statistics.mean(value[key] for value in values), abs_tol=1e-12),
                        f"Validation {metric} differs: {path}")
        predictions.append(values)
    require(finite_numbers(metrics), f"Non-finite metrics: {path}")
    require((path / "reward-model/config.json").is_file() and any((path / "reward-model").glob("*.safetensors")), f"Reward checkpoint missing: {path}")
    events = [json.loads(line) for line in (path / "events.jsonl").read_text().splitlines() if line.strip()]
    require(not any(row.get("state") in {"failed", "error"} for row in events), f"Failure event in completed run: {path}")
    generations = [row for row in events if "generated_tokens" in row]
    reflections = [row for row in generations if row.get("generation_kind") == "reflection"]
    normalizations = [row for row in events if row.get("stage") == "summary.normalize"]
    if config["method"] == "gepa":
        require(bool(reflections), f"GEPA completed without a real reflection call: {path}")
        if spec.get("stage") == "gepa-validity":
            require(all(row.get("ended_with_eos") and not row.get("output_capped") for row in reflections), f"Invalid/truncated reflection: {path}")
        else:
            for index, row in enumerate(events):
                if row.get("generation_kind") != "reflection" or "generated_tokens" not in row:
                    continue
                if row.get("ended_with_eos") and not row.get("output_capped"):
                    continue
                # FrozenLM discards a capped reflection unless its raw output already holds a
                # complete fenced final policy; only then may the parse step accept it.
                raw = events[index - 1] if index > 0 else {}
                outcome = events[index + 1] if index + 1 < len(events) else {}
                parsed = outcome.get("stage") == "reflection.parse"
                discarded = parsed and outcome.get("valid") is False and outcome.get("reason") == "output_capped"
                accepted = (parsed and outcome.get("valid") is True and raw.get("stage") == "reflection.output"
                            and final_policy_block(raw.get("raw_output", ""), require_fence=True) is not None)
                require(row.get("output_capped") is True and (discarded or accepted),
                        "Invalid/truncated reflection was neither discarded nor accepted with a complete "
                        f"fenced final policy: {path}")
        require(all(row.get("metric_calls", 0) > 0 for row in metrics["rounds"]), f"Missing GEPA metric accounting: {path}")
    quality = {
        "reflection_calls": len(reflections),
        "reflection_output_caps": sum(bool(row.get("output_capped")) for row in reflections),
        "malformed_proposals": sum(row.get("search", {}).get("invalid_proposals", 0) for row in metrics["rounds"]),
        "summary_generations": sum(row.get("generation_kind") == "summary" for row in generations),
        "summary_output_caps": sum(row.get("generation_kind") == "summary" and bool(row.get("output_capped")) for row in generations),
        "summary_normalizations": len(normalizations),
        "summaries_trimmed": sum(row.get("trimmed_words", 0) > 0 for row in normalizations),
        "summary_prefix_missing": sum(bool(row.get("prefix_missing")) for row in normalizations),
        "summary_preambles_removed": sum(bool(row.get("preamble_removed")) for row in normalizations),
        "instruction_changed": (path / "selected-instruction.txt").read_text() != (path / "seed-instruction.txt").read_text(),
    }
    return {"name": spec["name"], "config": config, "split": split, "provenance": provenance,
            "metrics": metrics, "predictions": predictions, "quality": quality, "prompt0_text": prompt0_text}


def compare_matched(records):
    """Same examples/protocol across seeds; same RM initialization within seed."""
    reference = records[0]
    reference_protocol = normalized_protocol(reference["config"])
    if any(record["config"].get("prompt0") for record in records):
        texts = {record.get("prompt0_text") for record in records}
        require(None not in texts and len(texts) == 1, "Unmatched initial prompt0 text")
    for record in records[1:]:
        protocol = normalized_protocol(record["config"])
        for key in ("train_ids", "validation_ids", "train_source_sha256", "test_source_sha256"):
            require(record["split"].get(key) == reference["split"].get(key), f"Unmatched {key}: {record['name']}")
        for key in reference_protocol.keys() | protocol.keys():
            if key not in {"method", "seed", "output"}:
                require(protocol.get(key) == reference_protocol.get(key), f"Unmatched protocol {key}: {record['name']}")
        require(record["provenance"]["models"].get("reward_revision") == reference["provenance"]["models"].get("reward_revision"), f"Reward model revision differs: {record['name']}")
    summarizers = [record for record in records if record["config"]["method"] != "none"]
    if summarizers:
        require(len({row["provenance"]["models"].get("summarizer_revision") for row in summarizers}) == 1, "Summarizer revisions differ")
        vllm_runs = [row for row in summarizers if row["config"].get("generation_backend") == "vllm"]
        if vllm_runs:
            generations = [row["provenance"].get("generation", {}) for row in vllm_runs]
            require(all(value.get("backend") == "vllm" and value.get("versions") for value in generations),
                    "Missing vLLM runtime provenance")
            for row, runtime in zip(vllm_runs, generations, strict=True):
                require(runtime.get("seed", row["config"]["seed"]) == row["config"]["seed"],
                        f"vLLM runtime seed differs from the run seed: {row['name']}")
            # Different training seeds intentionally use different generation seeds.
            shared = [{k: v for k, v in runtime.items() if k != "seed"} for runtime in generations]
            require(all(value == shared[0] for value in shared), "vLLM runtime settings differ")
    by_seed = {}
    for record in records:
        by_seed.setdefault(record["config"]["seed"], []).append(record)
    for seed, group in by_seed.items():
        require(len({row["provenance"]["reward_initial_sha256"] for row in group}) == 1, f"Initial RM hashes differ for seed {seed}")
        summarized = [row for row in group if row["config"]["method"] in {"fixed", "gepa"}]
        if len(summarized) > 1:
            require(len({row["metrics"]["warmup"]["parameter_sha256"] for row in summarized}) == 1,
                    f"Fixed/GEPA warmup differs for seed {seed}")


def repeatability_metrics(record):
    """Fill only diagnostics reconstructible for legacy constant-LR runs."""
    metrics = record["metrics"]
    result = {"warmup": dict(metrics["warmup"]), "rounds": [
        {**row, "rm_train": dict(row["rm_train"])} for row in metrics["rounds"]
    ]}
    protocol = normalized_protocol(record["config"])
    global_step = 0
    for phase in [result["warmup"]] + [row["rm_train"] for row in result["rounds"]]:
        steps = phase["optimizer_steps"]
        phase.setdefault("global_step_before", global_step)
        global_step += steps
        phase.setdefault("global_step_after", global_step)
        if protocol["rm_scheduler"] == "constant":
            phase.setdefault("learning_rates_used", [protocol["learning_rate"]] * steps)
            phase.setdefault("next_learning_rate", protocol["learning_rate"])
    return result


def compare_repeatability(first, second):
    compare_matched([first, second])
    first_metrics, second_metrics = repeatability_metrics(first), repeatability_metrics(second)
    for key in ("warmup", "rounds"):
        require(first_metrics[key] == second_metrics[key], f"Fixed repeatability gate failed: {key} differ")
    require(first["predictions"] == second["predictions"], "Fixed repeatability gate failed: predictions differ")


def aggregate(records, *, methods=METHODS, seeds=SEEDS):
    require(bool(records), "Need completed measurement runs")
    compare_matched(records)
    expected = {(method, seed) for method in methods for seed in seeds}
    identities = [(row["config"]["method"], row["config"]["seed"]) for row in records]
    require(len(identities) == len(set(identities)) and set(identities) == expected, "Need exactly one completed run per method and seed")
    rows = []
    for record in records:
        metrics, config = record["metrics"], record["config"]
        final = metrics["rounds"][-1]["validation"]
        rows.append({"method": config["method"], "seed": config["seed"],
                     "accuracy": final["accuracy"], "mean_preference_probability": final["mean_preference_probability"],
                     "search_objective": config.get("search_objective", "probability"),
                     "mean_log_preference_probability": final.get("mean_log_preference_probability"),
                     "mean_objective_score": final.get("mean_objective_score", final["mean_preference_probability"]),
                     "validation_examples": final["examples"], "optimizer_steps": metrics["warmup"]["optimizer_steps"] + sum(x["rm_train"]["optimizer_steps"] for x in metrics["rounds"]),
                     "metric_calls": sum(x.get("metric_calls", 0) for x in metrics["rounds"]),
                     "elapsed_seconds": metrics["elapsed_seconds"], "instruction_changed": record["quality"]["instruction_changed"],
                     "run": record["name"], "gepa_minus_fixed_pp": None})
    deltas = []
    for seed in seeds:
        selected = {row["method"]: row for row in rows if row["seed"] == seed}
        delta = 100 * (selected["gepa"]["accuracy"] - selected["fixed"]["accuracy"])
        selected["gepa"]["gepa_minus_fixed_pp"] = delta
        deltas.append({"seed": seed, "accuracy_delta_percentage_points": delta})
    summary = {}
    for method in methods:
        values = [row["accuracy"] for row in rows if row["method"] == method]
        summary[method] = {"seeds": len(values), "mean_accuracy": statistics.mean(values),
                           "sample_sd_accuracy": statistics.stdev(values) if len(values) > 1 else None, "min_accuracy": min(values), "max_accuracy": max(values)}
    delta_values = [row["accuracy_delta_percentage_points"] for row in deltas]
    return {
        "stage": "development_validation", "official_test_evaluated": False,
        "unique_validation_examples": len(records[0]["split"]["validation_ids"]),
        "interpretation": "The same held-out validation examples are reused across training seeds and methods. These are preliminary tuning results, not independent pooled samples or final test estimates.",
        "runs": rows, "summary": summary, "paired_gepa_minus_fixed": deltas,
        "paired_delta_mean_pp": statistics.mean(delta_values), "paired_delta_sample_sd_pp": statistics.stdev(delta_values) if len(delta_values) > 1 else None,
        "quality": {row["name"]: row["quality"] for row in records},
    }


def completed_or_unstarted(spec, output):
    """Reuse verified completed artifacts and reject any partial run."""
    path = Path(spec["config"]["output"])
    require(path.resolve() == (output / spec["name"]).resolve(),
            f"Saved run output is outside this batch: {path}")
    if not path.exists():
        return None
    status_path = path / "status.json"
    if status_path.is_file() and read_json(status_path).get("state") == "complete":
        return completed_run(spec)
    raise BatchError(f"Incomplete run preserved at {path}; start a new batch in a new output directory")


def execute_plan(plan, output, *, launch=subprocess.run):
    # Check the whole plan before changing snapshots, status, or partial attempts.
    # Completed legacy artifacts remain available for read-only comparison.
    for spec in plan["runs"]:
        config = spec["config"]
        if config.get("protocol", "development") != "development":
            raise BatchError("Development batches cannot execute plus-paper runs; use the final-run launcher")
        if config.get("reflection_mode", "scratchpad") == "scratchpad":
            continue
        status = Path(config["output"]) / "status.json"
        if status.is_file() and read_json(status).get("state") == "complete":
            continue
        raise BatchError("Direct/no-CoT execution was removed; start a new CoT batch. "
                         f"Saved artifacts are unchanged: {spec['name']}")
    print(f"Comparison output: {output}", flush=True)
    print(f"Monitor: {ROOT / 'scripts/check-results.sh'} {output} --watch 10", flush=True)
    completed = []
    gates = []
    active = None
    try:
        if "prompt0_text" in plan:
            snapshot = (output / "prompt0.txt").resolve()
            if not snapshot.exists():
                snapshot.write_text(plan["prompt0_text"] + "\n", encoding="utf-8")
            require(read_prompt0(snapshot) == plan["prompt0_text"],
                    "Batch prompt0.txt differs from the saved plan; restore it or start a new batch")
            require(all(spec["config"].get("prompt0") == str(snapshot) for spec in plan["runs"]),
                    "Batch runs must use the saved prompt0 snapshot")
        for spec in plan["runs"]:
            active = spec["name"]
            check_batch_stop(Path(spec["config"]["output"]))
            write_json(output / "batch-status.json", {"state": "running", "active_run": active, "completed_runs": [x["name"] for x in completed]})
            record = completed_or_unstarted(spec, output)
            if record is None:
                command = run_command(spec["config"])
                print(f"\n[{len(completed) + 1}/{len(plan['runs'])}] {shlex.join(command)}", flush=True)
                try:
                    launch(command, cwd=ROOT, check=True)
                except subprocess.CalledProcessError as error:
                    ack_path = output / "stop-ack.json"
                    if error.returncode == STOP_EXIT_CODE and ack_path.is_file():
                        ack = read_json(ack_path)
                        if ack.get("blocked_run") == active and ack.get("decision") in {"stop", "review"}:
                            raise PlannedBatchStop(ack["message"]) from None
                    raise
                record = completed_run(spec)
            else:
                print(f"\n[{len(completed) + 1}/{len(plan['runs'])}] Reusing completed run: {active}", flush=True)
            if spec["stage"] == "gepa-validity" and spec["config"].get("reflection_mode") != "direct":
                quality = check_smoke(Path(spec["config"]["output"]),
                                      reflection_minibatch_size=spec["config"].get("reflection_minibatch_size", 1))
                print(f"CoT smoke quality check passed: {quality}", flush=True)
            completed.append(record)
            if spec["stage"] != "measurement":
                gates.append(record)
                if len(gates) == 2:
                    compare_repeatability(gates[0], gates[1])
                    write_json(output / "gates.json", {"repeatability": "passed"})
                elif len(gates) == 3:
                    compare_matched([gates[0], gates[2]])
                    write_json(output / "gates.json", {"repeatability": "passed", "gepa_validity": "passed", "gepa_quality": record["quality"]})
            else:
                measurement = [row for row in completed if row not in gates]
                compare_matched(measurement)
        results = aggregate([row for row in completed if row not in gates],
                            methods=plan["methods"], seeds=plan["seeds"])
        write_json(output / "results.json", results)
        with (output / "results.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(results["runs"][0]))
            writer.writeheader()
            writer.writerows(results["runs"])
        write_json(output / "batch-status.json", {"state": "complete", "completed_runs": [x["name"] for x in completed]})
        print(f"Development results complete: {output / 'results.json'}", flush=True)
    except PlannedBatchStop as error:
        write_json(output / "batch-status.json", {"state": "stopped", "active_run": active,
                   "completed_runs": [x["name"] for x in completed], "reason": str(error)})
        print(f"Intentional batch stop: {error}", flush=True)
    except BaseException as error:
        write_json(output / "batch-status.json", {"state": "interrupted" if isinstance(error, KeyboardInterrupt) else "failed",
                   "active_run": active, "completed_runs": [x["name"] for x in completed], "error": str(error)})
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    destination = parser.add_mutually_exclusive_group()
    destination.add_argument("--output", help="New batch output directory; existing paths are rejected.")
    destination.add_argument("--execute", metavar="BATCH", help="Execute a saved plan; incomplete runs are rejected.")
    parser.add_argument("--plan-only", action="store_true", help="Save the complete plan without launching models.")
    parser.add_argument("--seeds", type=int, nargs="+", help="Matched training seeds; defaults to 42.")
    parser.add_argument("--methods", nargs="+", choices=["none", "fixed", "gepa"],
                        help="Matched methods; defaults to fixed gepa. Add none for the no-summary control.")
    parser.add_argument("--train-limit", type=int)
    parser.add_argument("--validation-limit", type=int)
    parser.add_argument("--rounds", type=int)
    parser.add_argument("--max-metric-calls", type=int, help="GEPA stopping threshold per measurement round.")
    parser.add_argument("--search-objective", choices=SEARCH_OBJECTIVES,
                        help="GEPA fitness; new batches default to log_probability.")
    parser.add_argument("--batch-size", type=int, help="Effective RM batch size shared by all methods; defaults to 128.")
    parser.add_argument("--rm-scheduler", choices=["constant", "plus"],
                        help="RM learning-rate schedule shared by all methods; defaults to plus.")
    parser.add_argument("--prompt0", help="UTF-8 file containing the initial shared instruction for fixed and GEPA runs.")
    parser.add_argument("--reflection-tokens", type=int,
                        help="Reflection output ceiling; defaults to 2048.")
    parser.add_argument("--reflection-minibatch-size", type=int,
                        help="Training examples per GEPA reflection and proposal screen; defaults to 1.")
    add_inference_arguments(parser, inherit=True)
    args = parser.parse_args()
    if args.execute:
        if overrides(args) or any(value is not None for value in (args.train_limit, args.validation_limit, args.rounds, args.max_metric_calls,
                                               args.prompt0, args.reflection_tokens,
                                               args.reflection_minibatch_size, args.batch_size, args.rm_scheduler,
                                               args.seeds, args.methods, args.search_objective)):
            parser.error("--execute uses the saved plan; do not supply new experiment settings")
        output = Path(args.execute).resolve()
        plan = read_json(output / "plan.json")
        if args.plan_only:
            print(f"Existing validation-only plan with {len(plan['runs'])} runs: {output / 'plan.json'}")
            return
        execute_plan(plan, output)
        return
    args.train_limit = 1024 if args.train_limit is None else args.train_limit
    args.validation_limit = 256 if args.validation_limit is None else args.validation_limit
    args.rounds = 2 if args.rounds is None else args.rounds
    args.max_metric_calls = 2048 if args.max_metric_calls is None else args.max_metric_calls
    args.batch_size = 128 if args.batch_size is None else args.batch_size
    args.rm_scheduler = "plus" if args.rm_scheduler is None else args.rm_scheduler
    args.search_objective = DEFAULT_SEARCH_OBJECTIVE if args.search_objective is None else args.search_objective
    args.reflection_minibatch_size = 1 if args.reflection_minibatch_size is None else args.reflection_minibatch_size
    if args.reflection_tokens is not None and args.reflection_tokens < 1:
        parser.error("Reflection token budget must be positive")
    if min(args.train_limit, args.validation_limit, args.rounds) < 1:
        parser.error("Training/validation limits and rounds must be positive")
    if args.batch_size < 1:
        parser.error("RM batch size must be positive")
    if not 1 <= args.reflection_minibatch_size <= args.train_limit:
        parser.error("Reflection minibatch size must be positive and cannot exceed the training limit")
    if args.max_metric_calls < 2 * args.validation_limit + 2 * args.reflection_minibatch_size:
        parser.error("Metric budget must cover initial validation and at least one fully validated proposal")
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    output = Path(args.output).resolve() if args.output else ROOT / "outputs" / f"uf-p2-results-{timestamp}"
    if output.exists():
        parser.error(f"Output already exists: {output}")
    try:
        plan = make_plan(output, train_limit=args.train_limit, validation_limit=args.validation_limit,
                         rounds=args.rounds, max_metric_calls=args.max_metric_calls, prompt0=args.prompt0,
                         reflection_tokens=args.reflection_tokens,
                         reflection_minibatch_size=args.reflection_minibatch_size,
                         batch_size=args.batch_size, rm_scheduler=args.rm_scheduler,
                         methods=METHODS if args.methods is None else args.methods,
                         seeds=SEEDS if args.seeds is None else args.seeds, generation=overrides(args),
                         search_objective=args.search_objective)
    except ValueError as error:
        parser.error(str(error))
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "plan.json", plan)
    write_json(output / "batch-status.json", {"state": "planned", "completed_runs": []})
    if args.plan_only:
        print(f"Saved validation-only plan with {len(plan['runs'])} runs: {output / 'plan.json'}")
        return
    execute_plan(plan, output)


if __name__ == "__main__":
    main()
