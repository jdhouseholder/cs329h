"""Prepare, execute, and collect one final GEPA run per released PLUS dataset."""

import argparse
from contextlib import contextmanager, redirect_stdout
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys

from experiment import provenance
from experiment.provenance import atomic_json, execution_manifest
from experiment.data import load_examples, verify_paper_data_hashes
from experiment.protocol import (
    PAPER_EVALUATION_SOURCE, PAPER_EVALUATION_SOURCES, paper_search_budget, recipe_details, rollout_batches, saved_selection_source,
)
from experiment.reflection import PAPER_POLICY_PARSER
from experiment.scoring import LEGACY_REWARD_ARITHMETIC, PLUS_REWARD_ARITHMETIC, LOG_PROBABILITY_FLOOR
from experiment.test_scores import read_final_predictions, validate_paper_evaluation, validated_predictions
from experiment.summary import seed_guidance


ROOT = Path(__file__).resolve().parents[1]
DATASETS = {
    "uf-p-2": ("run-gepa-uf-p2.sh", 69.4),
    "prism": ("run-gepa-prism.sh", 62.9),
    "uf-p-4": ("run-gepa-uf-p4.sh", 62.1),
}
# PLUS's published accuracy with the Qwen2.5-0.5B-Instruct reward model
# (arXiv:2507.13579). Its intervals cover seed variation; a single GEPA
# run's binomial interval covers only test-row sampling.
PLUS_REFERENCES = {
    "uf-p-2": {"accuracy_percent": 69.4, "interval_95_pp": 2.81, "seeds": 3,
               "source": "Table 1: mean and two-sided 95% t-interval over 3 seeds"},
    "prism": {"accuracy_percent": 62.9, "interval_95_pp": None, "seeds": None,
              "source": "Table 8: no interval or seed count reported"},
    "uf-p-4": {"accuracy_percent": 62.1, "interval_95_pp": 0.69, "seeds": 3,
               "source": "Table 1: mean and two-sided 95% t-interval over 3 seeds"},
}
FINAL_SELECTION_SOURCE = "rollout"


def wilson_interval(correct, examples, z=1.959963984540054):
    """Two-sided 95% Wilson score interval for a binomial proportion."""
    proportion = correct / examples
    scale = 1 + z * z / examples
    center = (proportion + z * z / (2 * examples)) / scale
    half = z * math.sqrt(proportion * (1 - proportion) / examples + z * z / (4 * examples * examples)) / scale
    return max(0.0, center - half), min(1.0, center + half)


def read(path):
    return json.loads(Path(path).read_text())


def digest(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def comparable_config(config):
    normalized = {key: value for key, value in config.items() if key not in {"output", "resume", "prepare_only"}}
    if normalized.get("reflection_mode") == "scratchpad":
        normalized.pop("reflection_mode")
    return normalized


def validate_final_recipe(config, dataset, *, prospective=False):
    """Apply the reporting contract to saved plans as well as new preparations."""
    size, minibatch = config.get("rollout_batch_size"), config.get("reflection_minibatch_size")
    expected = {"train_limit": 0, "validation_limit": 0, "validation_fraction": 0,
                "epochs": 1, "batch_size": 256, "rollout_batch_size": 256,
                "rm_scheduler": "plus",
                "summarizer": "Qwen/Qwen2.5-3B-Instruct", "reward_model": "Qwen/Qwen2.5-0.5B-Instruct",
                "max_input_tokens": 15360, "max_reward_tokens": 16384,
                "generation_backend": "vllm", "device": "cuda",
                "learning_rate": 9e-6, "search_objective": "log_probability", "max_proposals": 0,
                "reflection_minibatch_size": 3,
                "summary_tokens": 256, "reflection_tokens": 2048,
                "summary_temperature": 1.0, "summary_top_p": 1.0, "summary_top_k": -1,
                "reflection_temperature": 1.0, "reflection_top_p": 1.0, "reflection_top_k": -1,
                "summary_task_version": "fixed-prism-v1" if dataset == "prism" else "fixed-v1"}
    if prospective or "reward_arithmetic" in config or "summary_extraction" in config:
        expected.update(reward_arithmetic=PLUS_REWARD_ARITHMETIC, summary_extraction="plus_full_sequence",
                        reward_padding_side="tokenizer_default", reflection_policy_parser=PAPER_POLICY_PARSER,
                        plus_actor_postprocessing=True, summary_memoization=False, summary_cache=False)
    if (config.get("dataset") != dataset or config.get("seed") != 42 or config.get("method") != "gepa"
            or config.get("protocol") != "plus-paper" or config.get("evaluation_pair") != "eval"
            or config.get("reward_padding_side", "left") not in {"left", "tokenizer_default"}
            or config.get("selection_source") != FINAL_SELECTION_SOURCE
            or config.get("test_used_for_selection", False) is not False
            or config.get("evaluation_source", PAPER_EVALUATION_SOURCE) not in PAPER_EVALUATION_SOURCES
            or config.get("evaluate_test") is not True or config.get("deterministic") is not True
            or type(config.get("rounds")) is not int or config["rounds"] < 1
            or type(size) is not int or size < 1 or type(minibatch) is not int or minibatch < 1
            or config.get("max_metric_calls") != paper_search_budget(size, minibatch)
            or config.get("history_bundle") or config.get("prompt0")
            or config.get("reflection_template") or config.get("reflection_system")
            or config.get("reflection_mode", "scratchpad") != "scratchpad"
            or any(config.get(key) != value for key, value in expected.items())):
        raise ValueError(f"Unexpected final recipe for {dataset}; final results require rollout-only selection")


def validate_training_artifacts(spec, config, split, metrics, run, *, root):
    """A final result must cover the complete released, shuffled training episode."""
    path = root / "data/upstream/data" / spec["dataset"] / "train.jsonl"
    if digest(path) != spec["execution_inputs"]["data_sha256"]["train.jsonl"]:
        raise ValueError(f"Official training data changed: {path}")
    train = load_examples(path, spec["dataset"])
    batches, dropped = rollout_batches(train, argparse.Namespace(**config))
    rollout_ids = [[row.example_id for row in batch] for batch in batches]
    if len(batches) != config["rounds"] or split.get("train_ids") != [row.example_id for row in train]:
        raise ValueError(f"Completed run does not cover the released training episode: {run}")
    rollout_hash = hashlib.sha256(json.dumps(
        {"rollout_ids": rollout_ids, "dropped_train_ids": dropped}, sort_keys=True, separators=(",", ":")
    ).encode()).hexdigest()
    if spec["execution_inputs"].get("rollout_sha256") != rollout_hash:
        raise ValueError(f"Prepared rollout order differs from released training data: {run}")
    training = read(run / "rm-training.json")
    warmup_steps = math.ceil(0.03 * len(batches))
    peak_lr = config["learning_rate"]
    expected = {"protocol": "plus-paper", "train_examples": len(train), "warmup_epochs": 0,
                "schedule": "plus", "warmup_steps": warmup_steps, "initial_lr": peak_lr, "min_lr": 0.1 * peak_lr,
                "epochs_per_round": 1, "rounds": len(batches), "rollout_batch_size": 256,
                "effective_pair_batch_size": 256, "total_pair_exposures": 256 * len(batches),
                "total_optimizer_steps": len(batches), "episodes": 1, "drop_last": True,
                "rm_summary_timing": "before_prompt_update", "rollout_ids": rollout_ids,
                "dropped_train_ids": dropped}
    if any(training.get(key) != value for key, value in expected.items()):
        raise ValueError(f"Completed run has the wrong training schedule: {run}")
    warmup = metrics.get("warmup", {})
    if warmup.get("examples") != 0 or warmup.get("optimizer_steps") != 0:
        raise ValueError(f"Completed run has unexpected RM warmup: {run}")
    initial_hash = read(run / "provenance.json").get("reward_initial_sha256")
    if not initial_hash or warmup.get("parameter_sha256") != initial_hash:
        raise ValueError(f"Initial RM parameters differ from warmup provenance: {run}")
    # Linear warmup followed by the configured cosine decay to 10% of peak.
    rates = [peak_lr * step / warmup_steps for step in range(warmup_steps)]
    decay_steps = len(batches) - warmup_steps
    if decay_steps < 1:
        raise ValueError("Paper training requires an update after the initial zero-rate step")
    rates.extend(peak_lr * (0.1 + 0.45 * (1 + math.cos(math.pi * step / decay_steps)))
                 for step in range(decay_steps + 1))
    for index, record in enumerate(metrics["rounds"]):
        step = record.get("rm_train", {})
        expected_step = {"examples": 256, "optimizer_steps": 1, "global_step_before": index,
                         "global_step_after": index + 1}
        if any(step.get(key) != value for key, value in expected_step.items()):
            raise ValueError(f"Completed run has the wrong RM update in round {index}: {run}")
        fingerprint = step.get("parameter_sha256")
        if (not isinstance(fingerprint, str) or len(fingerprint) != 64
                or any(char not in "0123456789abcdef" for char in fingerprint)):
            raise ValueError(f"Missing or invalid trained RM fingerprint in round {index}: {run}")
        used = step.get("learning_rates_used", [])
        if (len(used) != 1 or not math.isclose(used[0], rates[index], rel_tol=1e-12, abs_tol=0)
                or not math.isclose(step["next_learning_rate"], rates[index + 1], rel_tol=1e-12, abs_tol=0)
                or (index == 0 and step.get("parameter_sha256") != initial_hash)):
            raise ValueError(f"RM update differs from the planned learning-rate schedule in round {index}: {run}")
    if all(record["rm_train"]["parameter_sha256"] == initial_hash for record in metrics["rounds"]):
        raise ValueError(f"RM parameters remained at initialization throughout training: {run}")
    return batches


def rollout_diagnostics(iteration, rows, values, rejected, reward_arithmetic=LEGACY_REWARD_ARITHMETIC):
    """Verify GEPA's positional scores against labeled outputs from this rollout."""
    outputs = [read(iteration / "outputs" / f"{index}.json") for index in range(len(rows))]
    if any(output.get("invalid") or output.get("selection_penalty") for output in outputs):
        # A failed full evaluation penalizes the entire batch. An instruction
        # rejected later may have a valid earlier full evaluation instead.
        if not rejected or any(
            output.get("selection_penalty") is not True or output.get("invalid") is not True
            or output.get("example_id") != row.example_id or output.get("scored_pair") != "reward"
            or output.get("chosen_reward") is not None or output.get("rejected_reward") is not None
            or output.get("search_score") != LOG_PROBABILITY_FLOOR - 1 or values[str(index)] != output["search_score"]
            for index, (row, output) in enumerate(zip(rows, outputs, strict=True))
        ):
            raise ValueError(f"Inconsistent GEPA selection penalty: {iteration}")
        return None
    config = {"evaluation_pair": "reward", "search_objective": "log_probability", "reward_arithmetic": reward_arithmetic}
    try:
        normalized = validated_predictions(config, rows, outputs)
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f"Invalid GEPA rollout evidence at {iteration}: {error}") from error
    if any(not math.isclose(values[str(index)], row["search_score"], rel_tol=0, abs_tol=1e-12)
           for index, row in enumerate(normalized)):
        raise ValueError(f"GEPA positional scores differ from measured rollout rewards: {iteration}")
    return {key: sum(row[key] for row in normalized) / len(rows)
            for key in ("accuracy", "probability", "log_probability")}


def validate_search_artifacts(config, rounds, run, batches):
    """Trace the winning full-rollout candidate from the configured seed through every round."""
    incoming = seed_guidance(config["summary_task_version"])
    if (run / "seed-instruction.txt").read_text().removesuffix("\n") != incoming:
        raise ValueError(f"Saved GEPA seed differs from the configured seed: {run}")
    rollout_size = config["rollout_batch_size"]
    positions = {str(index) for index in range(rollout_size)}
    for index, record in enumerate(rounds):
        directory = run / f"gepa-round-{index}"
        search = read(run / f"search-{index}.json")
        candidates = [candidate["summary_instructions"] for candidate in read(directory / "candidates.json")]
        rejected = read(run / f"summary-rejections-{index}.json")
        if (not candidates or candidates[0] != incoming or record.get("rm_summary_instruction") != incoming
                or record.get("search") != search or search.get("search_objective") != config["search_objective"]):
            raise ValueError(f"Inconsistent GEPA search or incoming instruction in round {index}")
        scores, diagnostics = {}, {}
        for path in directory.glob("iterations/*/val_scores.json"):
            meta = read(path.parent / "meta.json")
            candidate = meta["candidate_idx"]
            values = read(path)
            if (meta["accepted"] is not True or type(candidate) is not int or not 0 <= candidate < len(candidates)
                    or candidate in scores
                    or values.keys() != positions
                    or not all(type(v) in (int, float) and math.isfinite(v) for v in values.values())):
                raise ValueError(f"Invalid GEPA rollout scores in round {index}: {path}")
            scores[candidate] = sum(values[str(i)] for i in range(rollout_size)) / rollout_size
            if (path.parent / "components/summary_instructions.txt").read_text() != candidates[candidate]:
                raise ValueError(f"GEPA iteration recorded a different candidate instruction: {path}")
            diagnostics[candidate] = rollout_diagnostics(
                path.parent, batches[index], values, candidates[candidate] in rejected,
                config.get("reward_arithmetic", LEGACY_REWARD_ARITHMETIC),
            )
            if diagnostics[candidate] is not None and any(
                not math.isclose(value, meta["objective_scores"][key], rel_tol=0, abs_tol=1e-12)
                for key, value in diagnostics[candidate].items()
            ):
                raise ValueError(f"GEPA candidate diagnostics differ from rollout rewards: {path}")
        eligible = [i for i, instruction in enumerate(candidates) if instruction not in rejected]
        if set(scores) != set(range(len(candidates))) or 0 not in eligible:
            raise ValueError(f"Incomplete GEPA candidate evidence in round {index}")
        winner = max(eligible, key=scores.__getitem__)
        for prefix, candidate in (("seed", 0), ("selected", winner)):
            for field, key in (("accuracy", "accuracy"), ("preference_probability", "probability")):
                if not math.isclose(search[f"{prefix}_{field}"], diagnostics[candidate][key],
                                    rel_tol=0, abs_tol=1e-12):
                    raise ValueError(f"GEPA {prefix} {field} differs from rollout rewards in round {index}")
        instruction = (run / f"instruction-{index}.txt").read_text().removesuffix("\n")
        state = read(directory / "gepa_state.json")
        calls = record.get("metric_calls")
        # Final plans disable the proposal cap. A file-stopped partial search
        # can return normally; a full GEPA iteration can overshoot the budget.
        if (type(calls) is not int or calls != state["total_metric_calls"]
                or calls < max(config["max_metric_calls"], rollout_size * len(scores))
                or calls >= config["max_metric_calls"] + rollout_size + 2 * config["reflection_minibatch_size"]
                or search["stop_reasons"] != ["metric_budget"]
                or search["fully_evaluated_candidates"] != len(eligible)
                or search["fully_evaluated_challengers"] != len(eligible) - 1
                or search["selected_candidate"] != winner or instruction != candidates[winner]
                or search["instruction_changed"] is not (instruction != incoming)
                or not math.isclose(search["selected_objective_score"], scores[winner], rel_tol=0, abs_tol=1e-12)
                or not math.isclose(search["seed_objective_score"], scores[0], rel_tol=0, abs_tol=1e-12)):
            raise ValueError(f"Saved GEPA selection differs from rollout evidence in round {index}")
        incoming = instruction


def execution_inputs(config, *, root):
    """Read all pinned assets on CPU; do not construct a model or GPU worker."""
    data = root / "data/upstream/data" / config["dataset"]
    train = load_examples(data / "train.jsonl", config["dataset"])
    batches, dropped = rollout_batches(train, argparse.Namespace(**config))
    result = execution_manifest(config, root=root, rollouts=batches, dropped_ids=dropped)
    result["data_sha256"] = {name: digest(data / name) for name in ("train.jsonl", "test.jsonl")}
    result["launcher_sha256"] = {
        path.relative_to(root).as_posix(): digest(path)
        for path in sorted((root / "scripts").iterdir()) if path.suffix in {".py", ".sh"}
    }
    result["reflection_files_sha256"] = {
        key: digest(config[key]) for key in ("reflection_template", "reflection_system") if config.get(key)
    }
    return result


def check_inputs(spec, *, root):
    config = spec["config"]
    validate_final_recipe(config, spec["dataset"])
    if execution_inputs(config, root=root) != spec["execution_inputs"]:
        raise ValueError(f"Execution inputs changed after preparation for {spec['dataset']}; prepare a new batch")
    # Keep the coordinator free of CUDA contexts. Probe the same visible device
    # and interpreter the vLLM child uses, then release the context before launch.
    worker = root / config.get("vllm_python", ".venv-vllm/bin/python")
    probe = subprocess.run(
        [str(worker), "-c", "import sys; from experiment.vllm_worker import cuda_capacity_error; "
         "sys.exit(cuda_capacity_error(float(sys.argv[1])))", str(config.get("vllm_memory_fraction", 0.45))],
        cwd=root, capture_output=True, text=True, timeout=45,
    )
    if probe.returncode:
        raise RuntimeError(f"GPU preflight failed for {spec['dataset']}: {probe.stderr.strip()}. "
                           "The attempt is still unstarted.")


def final_command(root, dataset):
    launcher = DATASETS[dataset][0]
    return [str(root / "scripts" / launcher), "--seed", "42", "--evaluation-pair", "eval",
            "--selection-source", FINAL_SELECTION_SOURCE, "--no-summary-cache"]


def prepare(output, *, root=ROOT):
    root, output = Path(root).resolve(), Path(output).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=False)
    (output / "prepared").mkdir()
    (output / "runs").mkdir()
    plan = {"schema_version": 1, "created": now(), "seed": 42, "runs_per_dataset": 1,
            "root": str(root), "runs": [], "preparation_complete": False}
    atomic_json(output / "plan.json", plan)
    for dataset, (_, baseline) in DATASETS.items():
        prepared = output / "prepared" / dataset
        actual = output / "runs" / dataset / "attempt-001"
        actual.parent.mkdir()
        command = final_command(root, dataset)
        with (output / "prepared" / f"{dataset}.log").open("w") as log:
            subprocess.run(command + ["--prepare-only", "--output", str(prepared)], cwd=root,
                           stdout=log, stderr=subprocess.STDOUT, check=True)
        config = read(prepared / "config.json") | {"output": str(actual), "prepare_only": False}
        validate_final_recipe(config, dataset, prospective=True)
        spec = {"dataset": dataset, "config": config, "prepared": str(prepared),
                "plus_reference_accuracy_percent": baseline,
                "plus_reference": PLUS_REFERENCES[dataset],
                "execution_inputs": execution_inputs(config, root=root),
                "attempts": [{"output": str(actual), "command": command + ["--output", str(actual)],
                              "started": None}]}
        plan["runs"].append(spec)
        atomic_json(output / "plan.json", plan)
    inputs = plan["runs"][0]["execution_inputs"]
    for key in ("experiment_source_sha256", "upstream", "launcher_sha256"):
        if any(spec["execution_inputs"][key] != inputs[key] for spec in plan["runs"][1:]):
            raise ValueError("Sources changed during final batch preparation")
    plan["source_snapshot"] = provenance.freeze_batch_sources(output, root, inputs)
    atomic_json(output / "paper-runs.json", {"schema_version": 1, "final_plan": "plan.json",
                                            "runs": publication_entries(output, plan)})
    plan["preparation_complete"] = True
    atomic_json(output / "plan.json", plan)
    print(f"Prepared three runs without model loading or training: {output}", flush=True)
    return plan


def load_plan(batch):
    batch = Path(batch).expanduser().resolve()
    plan = read(batch / "plan.json")
    if (plan.get("schema_version") != 1 or not plan.get("preparation_complete")
            or [spec["dataset"] for spec in plan["runs"]] != list(DATASETS)
            or plan.get("seed") != 42 or plan.get("runs_per_dataset") != 1):
        raise ValueError("Incomplete or unsupported final-run plan")
    current = "source_snapshot" in plan or any("reward_arithmetic" in spec["config"] for spec in plan["runs"])
    if current:
        if "source_snapshot" not in plan:
            raise ValueError("Missing final batch source archive")
        for spec in plan["runs"]:
            validate_final_recipe(spec["config"], spec["dataset"], prospective=True)
            attempt = spec["attempts"][-1]
            if attempt["command"] != final_command(Path(plan["root"]), spec["dataset"]) + ["--output", attempt["output"]]:
                raise ValueError(f"Saved launch command differs from the final recipe: {spec['dataset']}")
        provenance.verify_batch_sources(batch, plan)
    return batch, plan


def publication_entries(batch, plan):
    """The prespecified attempts in the order used for the published tables."""
    labels = {"uf-p-2": "UF-P2", "uf-p-4": "UF-P4", "prism": "PRISM"}
    specs = {spec["dataset"]: spec for spec in plan["runs"]}
    return [{"dataset": dataset, "label": label, "path": str(
        Path(specs[dataset]["attempts"][-1]["output"]).relative_to(batch)
    )} for dataset, label in labels.items()]


def manifest_plan(manifest_path, manifest):
    """Bind a prepared publication manifest to its planned attempts."""
    if "final_plan" not in manifest:
        return None
    path = (manifest_path.parent / manifest["final_plan"]).resolve()
    if path.name != "plan.json":
        raise ValueError("Unexpected final-plan filename in paper manifest")
    batch, plan = load_plan(path.parent)
    if batch != manifest_path.parent.resolve() or manifest["runs"] != publication_entries(batch, plan):
        raise ValueError("Paper manifest differs from the attempts in the prepared final batch")
    return plan


def saved_run_spec(run, config, root):
    """Build a reporting spec for individually archived runs that predate batch preparation."""
    dataset = config["dataset"]
    pins = read(root / "reproducibility/data-sha256.json")
    inputs = read(run / "execution-inputs.json")
    return {"dataset": dataset, "config": config, "attempts": [{"output": str(run)}],
            "execution_inputs": inputs | {"data_sha256": {
                name: pins[f"data/{dataset}/{name}"] for name in ("train.jsonl", "test.jsonl")}}}


def collect_run(spec, *, root):
    """Validate saved final artifacts; this does not re-run GPU inference."""
    validate_final_recipe(spec["config"], spec["dataset"])
    verify_paper_data_hashes(root, spec["dataset"], spec["execution_inputs"]["data_sha256"])
    run = Path(spec["attempts"][-1]["output"])
    if read(run / "status.json").get("state") != "complete":
        raise ValueError(f"Run is not complete: {run}")
    config = read(run / "config.json")
    if comparable_config(config) != comparable_config(spec["config"]):
        raise ValueError(f"Completed run differs from the planned configuration: {run}")
    expected_inputs = {key: value for key, value in spec["execution_inputs"].items()
                       if key not in {"data_sha256", "launcher_sha256", "reflection_files_sha256"}}
    if read(run / "execution-inputs.json") != expected_inputs:
        raise ValueError(f"Completed run did not use the prepared execution inputs: {run}")
    if read(run / "provenance.json")["experiment_source_sha256"] != expected_inputs["experiment_source_sha256"]:
        raise ValueError(f"Completed run source provenance differs from preparation: {run}")
    split = read(run / "split.json")
    if any(split[f"{kind}_source_sha256"] != spec["execution_inputs"]["data_sha256"][f"{kind}.jsonl"]
           for kind in ("train", "test")):
        raise ValueError(f"Completed run used different released data: {run}")
    metrics = read(run / "metrics.json")
    rounds = metrics["rounds"]
    if len(rounds) != config["rounds"] or [r["round"] for r in rounds] != list(range(config["rounds"])):
        raise ValueError(f"Completed run has missing or reordered rounds: {run}")
    batches = validate_training_artifacts(spec, config, split, metrics, run, root=root)
    validate_search_artifacts(config, rounds, run, batches)
    del batches
    selection = saved_selection_source(config)
    if (metrics.get("protocol") != "plus-paper" or metrics.get("evaluation_source") not in PAPER_EVALUATION_SOURCES
            or metrics.get("evaluation_pair", "eval") != "eval"):
        raise ValueError(f"Completed run has the wrong evaluation protocol: {run}")
    last = config["rounds"] - 1
    if (metrics.get("selection_source") != "rollout" or split.get("selection_source") != "rollout"
            or split.get("evaluation_source") not in PAPER_EVALUATION_SOURCES or split.get("evaluation_pair") != "eval"):
        raise ValueError(f"Completed run does not record rollout-only selection: {run}")
    recipe = read(run / "recipe.json")
    # Historical runs recorded this additional boolean explicitly.
    if any(source.get("test_used_for_selection", False) is not False for source in (recipe, split, metrics)):
        raise ValueError(f"Inconsistent rollout selection metadata in {run}")
    expected_recipe = {"selection_source": "rollout", "selection_pair": "reward", "evaluation_pair": "eval",
                       "training_feedback_pair": "reward", "reward_training_pair": "train",
                       "test_evaluations": "final_round_only",
                       "reported_checkpoint": "final_post_update"}
    if (any(recipe.get(key) != value for key, value in expected_recipe.items())
            or recipe.get("reward_padding_side", "left") != config.get("reward_padding_side", "left")):
        raise ValueError(f"Completed run recipe does not match final evaluation policy: {run}")
    # Final scoring follows the last RM update.
    if (any("evaluation" in record for record in rounds[:-1])
            or any((run / f"evaluation-{index}.json").exists() for index in range(last))):
        raise ValueError(f"Expected final scoring after the last update in {run}")
    predictions = read_final_predictions(run, last)
    data = root / "data/upstream/data" / spec["dataset"] / "test.jsonl"
    if digest(data) != spec["execution_inputs"]["data_sha256"]["test.jsonl"]:
        raise ValueError(f"Evaluation data changed: {data}")
    examples = load_examples(data, spec["dataset"])
    normalized = validate_paper_evaluation(config, examples, predictions,
                                           [rounds[-1]["evaluation"], metrics["test"]])
    instruction = (run / "selected-instruction.txt").read_text().strip()
    if not instruction or instruction != (run / f"instruction-{last}.txt").read_text().strip():
        raise ValueError(f"Final selected instruction differs from the final round: {run}")
    checkpoint = run / "reward-model"
    if (not (checkpoint / "config.json").is_file()
            or not (list(checkpoint.glob("*.safetensors")) or list(checkpoint.glob("pytorch_model*.bin")))):
        raise ValueError(f"Final reward checkpoint is missing: {run}")
    from experiment.models import RewardModel

    try:
        with redirect_stdout(sys.stderr):
            saved_reward = RewardModel(str(checkpoint), device="cpu", init_value_head=False)
            parameter_hash = saved_reward.parameter_fingerprint()
    except Exception as error:
        raise ValueError(f"Final reward checkpoint cannot be loaded: {checkpoint}") from error
    if parameter_hash != rounds[-1]["rm_train"]["parameter_sha256"]:
        raise ValueError(f"Final reward checkpoint parameters differ from the last update: {run}")
    if "reward_arithmetic" in config:
        cache = read(run / "summary-cache.json")
        if (cache.get("enabled") is not False or cache.get("sources") != []
                or cache.get("reused_examples") != 0 or cache.get("training_imports_sha256")):
            raise ValueError(f"The final-run cache report records imported summaries: {run}")
        if recipe != recipe_details(argparse.Namespace(**config)):
            raise ValueError(f"Saved final recipe differs from the configured training and decoding settings: {run}")
        if metrics.get("checkpoint_artifacts_sha256") != provenance.package_hashes(checkpoint):
            raise ValueError(f"Saved checkpoint file hashes differ from the final training artifacts: {run}")
    correct = sum(row["accuracy"] for row in normalized)
    accuracy = correct / len(normalized)
    low, high = wilson_interval(correct, len(normalized))
    # Plans freeze training inputs. Always obtain the published comparator from
    # its reviewed table entry, including when reporting an older plan.
    reference = PLUS_REFERENCES[spec["dataset"]]
    return {"dataset": spec["dataset"], "run": str(run), "seed": config["seed"], "seeds": 1,
            "correct": int(correct), "examples": len(normalized), "accuracy": accuracy,
            "accuracy_percent": 100 * accuracy,
            "accuracy_wilson95_percent": [round(100 * low, 2), round(100 * high, 2)],
            "scored_pair": "eval", "rounds": len(rounds),
            "selection_source": selection,
            "plus_reference_accuracy_percent": reference["accuracy_percent"],
            "plus_reference": reference,
            "difference_pp": round(100 * accuracy - reference["accuracy_percent"], 2),
            "uncertainty_note": ("The Wilson interval treats test rows as independent Bernoulli trials for "
                                 "one GEPA run. Repeated pairs can induce dependence. PLUS reports t-intervals "
                                 "over three seeds on UF. The gaps are descriptive point differences."),
            "final_reward_parameter_sha256": parameter_hash,
            "validation": "saved_final_artifact_consistency_and_cpu_checkpoint_fingerprint",
            "artifacts_sha256": {name: digest(run / name) for name in (
                "config.json", "metrics.json", "selected-instruction.txt", "test-predictions.json")}}


def report(batch):
    batch, plan = load_plan(batch)
    root = Path(plan["root"])
    results = []
    for spec in plan["runs"]:
        try:
            result = collect_run(spec, root=root)
        except (OSError, ValueError, KeyError, TypeError) as error:
            result = {"dataset": spec["dataset"], "status": "unverified", "reason": str(error)}
        else:
            result["status"] = "complete"
        results.append(result)
    summary = {"created": now(), "runs_per_dataset": 1, "results": results,
               "complete": all(row["status"] == "complete" for row in results),
               "plus_reference": "arXiv:2507.13579; UF-P2/P4 Table 1, PRISM Table 8; published point estimates"}
    atomic_json(batch / "results.json", summary)
    if summary["complete"] and "source_snapshot" in plan:
        atomic_json(batch / "paper-runs.json", {"schema_version": 1, "final_plan": "plan.json",
                                                "runs": publication_entries(batch, plan)})
    print(json.dumps(summary, indent=2), flush=True)
    return summary


@contextmanager
def batch_lock(batch):
    with (batch / ".execute.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError("This final batch is already executing") from error
        yield


def execute(batch):
    batch, _ = load_plan(batch)
    with batch_lock(batch):
        # Another executor may have finished between our initial read and lock
        # acquisition. Read the plan again while holding the execution lock.
        batch, plan = load_plan(batch)
        root = Path(plan["root"])
        for spec in plan["runs"]:
            validate_final_recipe(spec["config"], spec["dataset"])
        for spec in plan["runs"]:
            attempt = spec["attempts"][-1]
            run = Path(attempt["output"])
            if run.exists():
                try:
                    collect_run(spec, root=root)
                except (OSError, ValueError, KeyError, TypeError) as error:
                    raise RuntimeError(f"Incomplete or invalid attempt preserved at {run}: {error}. "
                                       "Start a new run in a new output directory.") from error
                else:
                    print(f"Verified completed run; skipping {spec['dataset']}: {run}", flush=True)
                    continue
            if attempt.get("started"):
                raise RuntimeError(f"Incomplete attempt preserved at {run}; "
                                   "start a new run in a new output directory")
            # Check the complete pinned environment before every new GPU child.
            check_inputs(spec, root=root)
            attempt["started"] = now()
            atomic_json(batch / "plan.json", plan)
            print(f"Starting {spec['dataset']} seed 42: {run}", flush=True)
            with (run.parent / f"{run.name}.console.log").open("a") as log:
                process = subprocess.run(attempt["command"], cwd=root, stdout=log, stderr=subprocess.STDOUT)
            attempt.update(returncode=process.returncode, finished=now())
            atomic_json(batch / "plan.json", plan)
            if process.returncode:
                raise RuntimeError(f"{spec['dataset']} failed with exit {process.returncode}; later datasets were not started")
            collect_run(spec, root=root)  # Exit zero alone is insufficient to advance.
            report(batch)
        return report(batch)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--prepare", action="store_true")
    action.add_argument("--execute", metavar="BATCH")
    action.add_argument("--report", metavar="BATCH")
    parser.add_argument("--output", help="New batch directory for --prepare")
    args = parser.parse_args()
    if args.prepare != bool(args.output):
        parser.error("--prepare requires --output")
    if args.prepare:
        prepare(args.output)
    elif args.execute:
        if not execute(args.execute)["complete"]:
            raise SystemExit(1)
    elif not report(args.report)["complete"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
