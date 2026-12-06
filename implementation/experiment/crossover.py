"""Cross two saved summary sets through two final RMs, without generation or training."""

import argparse
from datetime import datetime, timezone
import gc
import json
import math
import os
from pathlib import Path
import time

from experiment.data import load_examples
from experiment.progress import event, monitor_run
from experiment.scoring import LEGACY_REWARD_ARITHMETIC, pair_preference_scores
from experiment.test_scores import comparison_metadata, selection_metadata
from experiment.run import fingerprint
from experiment.tracking import log_metrics, track_run

ROOT = Path(__file__).resolve().parents[1]
LABELS = ("fixed", "gepa")
TOLERANCE = 1e-6


def read_json(path):
    return json.loads(path.read_text())


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def load_inputs(args):
    """Fail before loading models if runs or saved predictions are not comparable."""
    runs = {label: Path(getattr(args, f"{label}_run")).resolve() for label in LABELS}
    paths = {label: Path(getattr(args, f"{label}_predictions")).resolve() for label in LABELS}
    configs, splits, predictions, saved_devices = {}, {}, {}, {}
    for label in LABELS:
        run = runs[label]
        config, metrics = read_json(run / "config.json"), read_json(run / "metrics.json")
        if (read_json(run / "status.json").get("state") != "complete"
                or "elapsed_seconds" not in metrics
                or len(metrics.get("rounds", [])) != config["rounds"]):
            raise ValueError(f"Run is not complete: {run}")
        if config["method"] != label or not (run / "reward-model/config.json").is_file():
            raise ValueError(f"Expected {label} run with saved final reward-model: {run}")
        configs[label], splits[label] = config, read_json(run / "split.json")
        selection_metadata(config, splits[label], metrics)
        for key in ("train_ids", "validation_ids"):
            if not isinstance(splits[label].get(key), list) or not splits[label][key]:
                raise ValueError(f"Missing {key} in {label} split")
        if not (run / "seed-instruction.txt").read_text().strip():
            raise ValueError(f"Empty seed instruction: {run}")
        predictions[label] = read_json(paths[label])
        provenance = paths[label].with_name("provenance.json")
        if paths[label].parent == run:
            saved_devices[label] = config["device"]
        elif provenance.exists():
            saved = read_json(provenance)
            if Path(saved.get("run", "")).resolve() != run:
                raise ValueError(f"Predictions belong to another run: {paths[label]}")
            recorded = {"test_source_sha256": splits[label]["test_source_sha256"],
                        "reward_parameter_sha256": metrics["rounds"][-1]["rm_train"]["parameter_sha256"]}
            if any(key in saved and saved[key] != expected for key, expected in recorded.items()):
                raise ValueError(f"External predictions differ from the run's test data or checkpoint: {paths[label]}")
            for key, filename in (("config_sha256", "config.json"), ("instruction_sha256", "selected-instruction.txt")):
                if key in saved and saved[key] != fingerprint(run / filename):
                    raise ValueError(f"External predictions differ from the run's {filename}: {paths[label]}")
            saved_devices[label] = saved["device"]
        else:
            raise ValueError(f"External predictions require provenance.json: {paths[label]}")
    protocols = {label: comparison_metadata(runs[label], configs[label], splits[label])["comparison_protocol"]
                 for label in LABELS}
    for key in protocols["fixed"] | protocols["gepa"]:
        if protocols["fixed"].get(key) != protocols["gepa"].get(key):
            raise ValueError(f"Runs differ in {key}")
    if configs["fixed"]["seed"] != configs["gepa"]["seed"]:
        raise ValueError("Runs differ in seed")
    if splits["fixed"]["released_test_rows"] != splits["gepa"]["released_test_rows"]:
        raise ValueError("Runs differ in released test row count")
    dataset = configs["fixed"]["dataset"]
    test_path = ROOT / "data/upstream/data" / dataset / "test.jsonl"
    if fingerprint(test_path) != splits["fixed"]["test_source_sha256"]:
        raise ValueError("Official test data changed since training")
    examples = load_examples(test_path, dataset)
    expected_ids = [example.example_id for example in examples]
    if not examples or len(examples) != splits["fixed"]["released_test_rows"]:
        raise ValueError("Official test row count differs from the saved runs")
    for label in LABELS:
        if [row["example_id"] for row in predictions[label]] != expected_ids:
            raise ValueError(f"{label} predictions must cover the complete official test split in order")
        for row in predictions[label]:
            target = configs[label].get("evaluation_pair", "reward")
            if row.get("scored_pair", "reward") != target or ("evaluation_pair" in configs[label] and "scored_pair" not in row):
                raise ValueError(f"Saved {label} prediction has a different evaluation target")
            if (not isinstance(row["summary"], str)
                    or (configs[label].get("protocol") != "plus-paper" and not row["summary"].strip())):
                raise ValueError(f"Missing {label} summary for {row['example_id']}")
            if not all(math.isfinite(row[key]) for key in ("chosen_reward", "rejected_reward")):
                raise ValueError(f"Nonfinite saved rewards for {row['example_id']}")
    limit = args.limit or len(examples)
    return runs, configs, predictions, saved_devices, examples[:limit], len(examples)


def metrics(rows):
    if not rows:
        return {"examples": 0}
    n = len(rows)
    return {"examples": n, "correct": sum(row["accuracy"] for row in rows),
            "accuracy": sum(row["accuracy"] for row in rows) / n,
            "mean_margin": sum(row["margin"] for row in rows) / n,
            "mean_probability": sum(row["probability"] for row in rows) / n,
            "mean_nll": sum(row["nll"] for row in rows) / n}


def paired(first, second):
    """Second-minus-first metrics on exactly matched example IDs."""
    second_by_id = {row["example_id"]: row for row in second}
    pairs = [(row, second_by_id[row["example_id"]]) for row in first if row["example_id"] in second_by_id]
    if not pairs:
        return {"examples": 0}
    wins = sum(b["accuracy"] > a["accuracy"] for a, b in pairs)
    losses = sum(b["accuracy"] < a["accuracy"] for a, b in pairs)
    return {"examples": len(pairs), "wins": wins, "losses": losses,
            "ties": len(pairs) - wins - losses, "accuracy_delta_pp": 100 * (wins - losses) / len(pairs),
            "mean_margin_delta": sum(b["margin"] - a["margin"] for a, b in pairs) / len(pairs),
            "mean_nll_delta": sum(b["nll"] - a["nll"] for a, b in pairs) / len(pairs)}


def run(args):
    if args.limit < 0 or args.threads < 1:
        raise ValueError("--limit must be nonnegative and --threads must be positive")
    runs, configs, predictions, saved_devices, examples, official_n = load_inputs(args)
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    with track_run(output, vars(args), kind="crossover"), monitor_run(output):
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        import torch
        from experiment.models import RewardModel

        torch.set_num_threads(args.threads)
        if args.device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable; run on the GPU host or explicitly pass --device cpu")
        deterministic = configs["fixed"].get("deterministic", True)
        torch.use_deterministic_algorithms(deterministic)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = deterministic
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
        started = time.monotonic()
        cells = {model: {summary: [] for summary in LABELS} for model in LABELS}
        diagonal = {label: {"examples": 0, "reward_mismatches": 0, "accuracy_flips": 0,
                            "max_reward_error": 0.0, "saved_device": saved_devices[label]}
                    for label in LABELS}
        result = {
            "complete": False, "device": args.device, "torch_version": torch.__version__,
            "precision": "CUDA BF16 autocast" if args.device == "cuda" else "CPU float32",
            "note": ("All four cells reuse summaries from the completed test evaluations and score them with frozen "
                     "checkpoints on the same device. CPU float32 may differ from saved CUDA BF16 results."),
            "runs": {label: str(runs[label]) for label in LABELS},
            "prediction_sources": {label: str(Path(getattr(args, f"{label}_predictions")).resolve()) for label in LABELS},
            "official_test_examples": official_n, "requested_examples": len(examples),
            "evaluation_pair": configs["fixed"].get("evaluation_pair", "reward"),
            "selection": "all official test rows" if len(examples) == official_n else "first N official test rows in release order",
            "diagonal_replay": diagonal,
        }

        def save():
            result["elapsed_seconds"] = time.monotonic() - started
            result["matrix"] = {model: {summary: metrics(cells[model][summary]) for summary in LABELS} for model in LABELS}
            result["summary_effect_gepa_minus_fixed"] = {model: paired(cells[model]["fixed"], cells[model]["gepa"]) for model in LABELS}
            result["rm_effect_gepa_minus_fixed"] = {summary: paired(cells["fixed"][summary], cells["gepa"][summary]) for summary in LABELS}
            write_json(output / "results.json", result)

        save()
        event("crossover", "Scoring saved summaries only", examples=len(examples), device=args.device,
              total_reward_calls=4 * len(examples))
        with (output / "predictions.jsonl").open("w", buffering=1) as handle:
            for model_label in LABELS:
                event("crossover.model", "Loading final reward model", model=model_label)
                arithmetic = configs[model_label].get("reward_arithmetic", LEGACY_REWARD_ARITHMETIC)
                reward = RewardModel(str(runs[model_label] / "reward-model"), device=args.device,
                                     max_length=configs[model_label]["max_reward_tokens"], init_value_head=False,
                                     padding_side=configs[model_label].get("reward_padding_side", "left"),
                                     reward_arithmetic=arithmetic)
                expected = read_json(runs[model_label] / "metrics.json")["rounds"][-1]["rm_train"]["parameter_sha256"]
                if reward.parameter_fingerprint() != expected:
                    raise ValueError(f"Final {model_label} checkpoint differs from training")
                reward.model.requires_grad_(False)
                for index, example in enumerate(examples):
                    pair = example.eval_pair if result["evaluation_pair"] == "eval" else example.reward_pair
                    for summary_label in LABELS:
                        source = predictions[summary_label][index]
                        chosen, rejected = reward.score(source["summary"], pair.prompt, pair.chosen, pair.rejected)
                        margin = chosen - rejected
                        if not all(math.isfinite(value) for value in (chosen, rejected, margin)):
                            raise ValueError(f"Nonfinite crossover rewards for {example.example_id}")
                        scores = pair_preference_scores(chosen, rejected, reward_arithmetic=arithmetic)
                        row = {"example_id": example.example_id, "reward_model": model_label,
                               "summary_source": summary_label, "summary": source["summary"],
                               "chosen_reward": chosen, "rejected_reward": rejected, "margin": margin,
                               "accuracy": int(scores["accuracy"]), "probability": scores["probability"],
                               "nll": -scores["log_probability"]}
                        cells[model_label][summary_label].append(row)
                        handle.write(json.dumps(row) + "\n")
                        if model_label == summary_label:
                            replay = diagonal[model_label]
                            error = max(abs(chosen - source["chosen_reward"]), abs(rejected - source["rejected_reward"]))
                            replay["examples"] += 1
                            replay["reward_mismatches"] += int(error > TOLERANCE)
                            replay["accuracy_flips"] += int(row["accuracy"] != int(source["chosen_reward"] > source["rejected_reward"]))
                            replay["max_reward_error"] = max(replay["max_reward_error"], error)
                            if error > TOLERANCE and replay["reward_mismatches"] == 1:
                                event("crossover.replay", "Saved diagonal rewards differ; continuing all four cells on the current backend",
                                      model=model_label, example_id=example.example_id, reward_error=error,
                                      saved_device=saved_devices[model_label], device=args.device)
                    if (index + 1) % 25 == 0 or index + 1 == len(examples):
                        save()
                        event("crossover.progress", "Scored both summary sets", model=model_label,
                              completed=index + 1, total=len(examples),
                              fixed_accuracy=round(metrics(cells[model_label]["fixed"])["accuracy"], 4),
                              gepa_accuracy=round(metrics(cells[model_label]["gepa"])["accuracy"], 4))
                del reward
                gc.collect()
                if args.device == "cuda":
                    torch.cuda.empty_cache()
        result["complete"] = True
        result["diagonals_match_saved_rewards"] = all(
            row["reward_mismatches"] == 0 and row["accuracy_flips"] == 0 for row in diagonal.values()
        )
        save()
        log_metrics("crossover", result["matrix"])
        log_metrics("run", {"elapsed_seconds": result["elapsed_seconds"]})
        print("\nReward model        Fixed summaries    GEPA summaries")
        for model in LABELS:
            print(f"{model:18} {100 * result['matrix'][model]['fixed']['accuracy']:14.2f}% {100 * result['matrix'][model]['gepa']['accuracy']:16.2f}%")
        if not result["diagonals_match_saved_rewards"]:
            print("Saved diagonal rewards did not replay exactly; use the four recomputed cells together and inspect diagonal_replay.")
        print(f"\nSaved results: {output / 'results.json'}", flush=True)
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for label in LABELS:
        parser.add_argument(f"--{label}-run", required=True)
        parser.add_argument(f"--{label}-predictions", required=True)
    parser.add_argument("--output", default=str(ROOT / "outputs" / ("crossover-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ"))))
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--limit", type=int, default=0, help="Replay the first N rows of the completed test evaluation (0 replays all rows)")
    parser.add_argument("--threads", type=int, default=4, help="PyTorch CPU threads")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
