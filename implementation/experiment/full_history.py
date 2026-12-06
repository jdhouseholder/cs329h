"""Run a longer matched fixed/GEPA trajectory using saved CoT + full histories."""

import argparse
import csv
from datetime import datetime, timezone
import math
from pathlib import Path
import shutil

from experiment.batch import ROOT, BatchError, execute_plan, read_json, require, write_json
from experiment.history import file_hash, saved_history_bundle
from experiment.prompts import read_prompt0
from experiment.run import prepare
from experiment.status import paired_deltas, read_json as read_live_json
from experiment.inference import add_arguments as add_inference_arguments, overrides, settings as inference_settings
from experiment.scoring import DEFAULT_SEARCH_OBJECTIVE, SEARCH_OBJECTIVES


KIND = "full_history_trajectory"


def make_plan(source_run, output, *, rounds=10, seed=None, epochs=None, max_metric_calls=None, generation=None,
              search_objective=DEFAULT_SEARCH_OBJECTIVE):
    """Reuse immutable inputs from a failed or completed run, never its weights."""
    source_run, output = Path(source_run).resolve(), Path(output).resolve()
    config = read_json(source_run / "config.json")
    require(config.get("dataset") == "uf-p-2" and config.get("reflection_mode", "scratchpad") == "scratchpad",
            "Choose a UF-P2 run using CoT reflection and full histories")
    config.pop("reflection_mode", None)
    split = read_json(source_run / "split.json")
    bundle = saved_history_bundle(source_run, split)
    require(bundle is not None and config.get("history_bundle"),
            "Source run has no saved full-history bundle; prepare full histories first")
    instruction = read_prompt0(source_run / "seed-instruction.txt")
    bundle.verify_run(argparse.Namespace(**config), split, instruction)
    config.pop("prepare_only", None)
    require(search_objective in SEARCH_OBJECTIVES, "Unknown search objective")
    config.update(rounds=rounds, evaluate_test=False, search_objective=search_objective,
                  summary_cache=False, summary_memoization=False)
    config.update(generation or {})
    config.update(inference_settings(config))
    for key, value in (("seed", seed), ("epochs", epochs), ("max_metric_calls", max_metric_calls)):
        if value is not None:
            config[key] = value
    for key in ("rounds", "epochs", "batch_size", "max_metric_calls"):
        require(type(config.get(key)) is int and config[key] > 0, f"{key} must be a positive integer")
    require(type(config.get("seed")) is int and 0 <= config["seed"] < 2**32,
            "seed must be between 0 and 2**32 - 1")
    require(config["max_metric_calls"] >= 2 * len(split["validation_ids"]) + 2 * config["reflection_minibatch_size"],
            "Metric budget must cover initial validation and at least one fully validated proposal")
    require(not output.exists(), f"Output already exists: {output}; use --execute for its saved plan")
    output.mkdir(parents=True)
    history_path = output / "history-bundle.json"
    shutil.copyfile(source_run / "history-bundle.json", history_path)
    prompt_path = output / "prompt0.txt"
    prompt_path.write_text(instruction + "\n", encoding="utf-8")
    config.update(history_bundle=str(history_path), prompt0=str(prompt_path))
    runs = []
    for method in ("fixed", "gepa"):
        name = f"{method}-{config['seed']}"
        runs.append({"name": name, "stage": "measurement",
                     "config": dict(config, method=method, output=str(output / name))})
    steps_per_phase = math.ceil(len(split["train_ids"]) / config["batch_size"]) * config["epochs"]
    return {
        "version": 1, "kind": KIND, "created_at": datetime.now(timezone.utc).isoformat(),
        "purpose": "Development learning curves on the validation split with CoT and full histories fixed.",
        "source_run": str(source_run), "seeds": [config["seed"]], "methods": ["fixed", "gepa"],
        "prompt0_text": instruction, "history_bundle_sha256": file_hash(history_path),
        "training_budget": {"warmup_epochs": config["epochs"], "epochs_per_round": config["epochs"],
                            "rounds": rounds, "optimizer_steps_per_phase": steps_per_phase,
                            "total_optimizer_steps_per_method": steps_per_phase * (1 + rounds)},
        "gate_policy": "Trajectory pilot: data/snapshot preflight and normal run validation; no separate model smoke gates.",
        "metric_budget_note": "Metric-call threshold is per round and may be crossed by an evaluation batch.",
        "runs": runs,
    }


def validate_snapshots(plan, output):
    require(plan.get("kind") == KIND, "Use a saved full-history trajectory plan")
    history_path, prompt_path = output / "history-bundle.json", output / "prompt0.txt"
    require(file_hash(history_path) == plan["history_bundle_sha256"], "Saved history bundle changed")
    require(read_prompt0(prompt_path) == plan["prompt0_text"], "Saved starting instruction changed")
    for spec in plan["runs"]:
        config = spec["config"]
        require(config.get("history_bundle") == str(history_path)
                and config.get("prompt0") == str(prompt_path), "Runs must use the batch's saved full-history inputs")
        require(Path(config["output"]).resolve() == output / spec["name"], "Run output is outside this batch")
        require(config.get("reflection_mode", "scratchpad") == "scratchpad" and not config.get("evaluate_test"),
                "This launcher requires CoT and development-only evaluation")
    reference = plan["runs"][0]["config"]
    for spec in plan["runs"][1:]:
        require({k: v for k, v in spec["config"].items() if k not in {"method", "output"}}
                == {k: v for k, v in reference.items() if k not in {"method", "output"}},
                "Fixed and GEPA must have identical inputs and training budgets")


def preflight(plan, output):
    """Verify the current data against the saved histories without model weights."""
    validate_snapshots(plan, output)
    directory = output / "data-check"
    directory.mkdir(exist_ok=True)
    prepare(argparse.Namespace(**plan["runs"][0]["config"]), directory)


def write_trajectory(plan, output):
    """Export completed rounds, including partial trajectories after a failure."""
    rows = []
    paths = {spec["config"]["method"]: Path(spec["config"]["output"]) for spec in plan["runs"]}
    deltas = dict(paired_deltas(paths["fixed"], paths["gepa"]))
    for spec in plan["runs"]:
        config = spec["config"]
        metrics = read_live_json(Path(config["output"]) / "metrics.json")
        steps = metrics.get("warmup", {}).get("optimizer_steps", 0)
        for record in metrics.get("rounds", []):
            steps += record["rm_train"]["optimizer_steps"]
            search, validation = record.get("search", {}), record["validation"]
            round_number = record["round"] + 1
            rows.append({
                "method": config["method"], "seed": config["seed"], "round": round_number,
                "accuracy": validation["accuracy"],
                "mean_preference_probability": validation["mean_preference_probability"],
                "mean_log_preference_probability": validation.get("mean_log_preference_probability"),
                "search_objective": config.get("search_objective", "probability"),
                "mean_objective_score": validation.get("mean_objective_score", validation["mean_preference_probability"]),
                "seed_search_objective_score": search.get("seed_objective_score", search.get("seed_preference_probability")),
                "selected_search_objective_score": search.get("selected_objective_score", search.get("selected_preference_probability")),
                "cumulative_rm_optimizer_steps": steps, "gepa_metric_calls": record.get("metric_calls", 0),
                "instruction_changed": search.get("instruction_changed", False),
                "seed_search_probability": search.get("seed_preference_probability"),
                "selected_search_probability": search.get("selected_preference_probability"),
                "summary_rejected_candidates": search.get("summary_rejected_candidates", 0),
                "instruction_rejected_candidates": search.get("instruction_rejected_candidates", 0),
                "gepa_minus_fixed_pp": deltas.get(round_number) if config["method"] == "gepa" else None,
            })
    write_json(output / "trajectory.json", {"stage": "development_validation", "rounds": rows})
    if rows:
        with (output / "trajectory.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    print(f"Saved {len(rows)} completed method/round measurements: {output / 'trajectory.json'}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--from-run", help="Failed or completed CoT run with a saved full-history bundle.")
    source.add_argument("--execute", metavar="BATCH", help="Execute a saved plan; incomplete runs are rejected.")
    source.add_argument("--report", help="Export completed rounds of an existing trajectory, without running models.")
    parser.add_argument("--output", help="New output directory; never overwrite the source run.")
    parser.add_argument("--plan-only", action="store_true", help="Save and audit inputs without launching models.")
    parser.add_argument("--rounds", type=int, help="Alternating GEPA/RM rounds; defaults to 10.")
    parser.add_argument("--epochs", type=int, help="RM epochs in warmup and every round; defaults to the source run.")
    parser.add_argument("--seed", type=int, help="One matched seed; defaults to the source run.")
    parser.add_argument("--max-metric-calls", type=int, help="GEPA budget per round; defaults to the source run.")
    parser.add_argument("--search-objective", choices=SEARCH_OBJECTIVES,
                        help="GEPA fitness; new trajectories default to log_probability.")
    add_inference_arguments(parser, inherit=True)
    args = parser.parse_args()
    if not args.from_run and (overrides(args) or any(value is not None for value in
                                 (args.output, args.rounds, args.epochs, args.seed, args.max_metric_calls, args.search_objective))):
        parser.error("--execute/--report use the saved plan; do not supply new settings")
    if args.report and args.plan_only:
        parser.error("--report only exports existing measurements")
    try:
        if args.from_run:
            stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
            output = Path(args.output).resolve() if args.output else ROOT / "outputs" / f"uf-p2-full-history-{stamp}"
            plan = make_plan(args.from_run, output, rounds=10 if args.rounds is None else args.rounds,
                             seed=args.seed, epochs=args.epochs, max_metric_calls=args.max_metric_calls,
                             generation=overrides(args),
                             search_objective=args.search_objective or DEFAULT_SEARCH_OBJECTIVE)
            write_json(output / "plan.json", plan)
            write_json(output / "batch-status.json", {"state": "planned", "completed_runs": []})
        else:
            output = Path(args.execute or args.report).resolve()
            plan = read_json(output / "plan.json")
        validate_snapshots(plan, output)
        if args.report:
            write_trajectory(plan, output)
            return
        preflight(plan, output)
    except (BatchError, ValueError, OSError) as error:
        parser.error(str(error))
    budget = plan["training_budget"]
    print(f"CoT + full history: fixed and GEPA, seed {plan['seeds'][0]}, {budget['rounds']} rounds, "
          f"{budget['total_optimizer_steps_per_method']} RM optimizer steps each.", flush=True)
    print(f"Saved plan: {output / 'plan.json'}", flush=True)
    if args.plan_only:
        print(f"Start: {ROOT / 'scripts/run-full-history.sh'} --execute {output}", flush=True)
        return
    try:
        execute_plan(plan, output)
    finally:
        write_trajectory(plan, output)


if __name__ == "__main__":
    main()
