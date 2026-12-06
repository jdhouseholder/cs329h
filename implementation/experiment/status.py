"""Read a live results batch without loading models or changing experiment state."""

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]


def read_json(path):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return {}  # A writer may be midway through an artifact.


def read_events(path):
    try:
        lines = path.read_text().splitlines()
    except OSError:
        return []
    result = []
    for line in lines:
        try:
            row = json.loads(line)
            if isinstance(row, dict):
                result.append(row)
        except ValueError:
            pass
    return result


def rounds(path):
    return {row["round"]: row["validation"]
            for row in read_json(path / "metrics.json").get("rounds", [])
            if isinstance(row, dict) and isinstance(row.get("round"), int)
            and isinstance(row.get("validation"), dict)
            and isinstance(row["validation"].get("accuracy"), (float, int))
            and math.isfinite(row["validation"]["accuracy"])}


def paired_deltas(fixed, gepa):
    """Only compare the same data, seed and completed training round."""
    fixed_config, gepa_config = read_json(fixed / "config.json"), read_json(gepa / "config.json")
    if fixed_config.get("seed") is None or fixed_config.get("seed") != gepa_config.get("seed"):
        return []
    ids = read_json(fixed / "split.json").get("validation_ids")
    if not ids or ids != read_json(gepa / "split.json").get("validation_ids"):
        return []
    fixed_rounds, gepa_rounds = rounds(fixed), rounds(gepa)
    return [(index + 1, 100 * (gepa_rounds[index]["accuracy"] - fixed_rounds[index]["accuracy"]))
            for index in sorted(fixed_rounds.keys() & gepa_rounds.keys())
            if fixed_rounds[index].get("examples") == gepa_rounds[index].get("examples") == len(ids)]


def summary_rejections(path, index):
    """Collect exact rejected instructions within one frozen-RM search."""
    saved = read_json(path / f"summary-rejections-{index}.json")
    rejected = dict(saved) if isinstance(saved, dict) else {}
    current_round = None
    for row in read_events(path / "events.jsonl"):
        if row.get("stage") == "round" and row.get("message") == "Starting":
            current_round = row.get("index")
        if (current_round == index + 1 and row.get("stage") in {"gepa.summary_rejection", "gepa.instruction_rejection"}
                and isinstance(row.get("instruction"), str)):
            rejected[row["instruction"]] = row
    return rejected


def candidate_instruction(directory, candidates):
    try:
        return (directory / "components" / "summary_instructions.txt").read_text()
    except OSError:
        candidate_index = read_json(directory / "meta.json").get("candidate_idx")
        if (isinstance(candidates, list) and isinstance(candidate_index, int)
                and 0 <= candidate_index < len(candidates)
                and isinstance(candidates[candidate_index], dict)):
            return candidates[candidate_index].get("summary_instructions")
    return None


def search_snapshot(path, index):
    from experiment.scoring import LOG_PROBABILITY_FLOOR

    config = read_json(path / "config.json")
    objective = config.get("search_objective", "probability")
    rejected = summary_rejections(path, index)
    saved = read_json(path / f"search-{index}.json")
    if saved:
        copied = sum(row.get("error_type") == "InstructionCopyError" for row in rejected.values())
        saved["summary_rejected_candidates"] = max(saved.get("summary_rejected_candidates", 0), len(rejected) - copied)
        saved["instruction_rejected_candidates"] = max(saved.get("instruction_rejected_candidates", 0), copied)
        return saved, "finished"
    directory = path / f"gepa-round-{index}" / "iterations"
    seed = read_json(directory / "seed" / "val_scores.json")
    if config.get("selection_source") == "rollout":
        rollouts = read_json(path / "rm-training.json").get("rollout_ids", [])
        expected = len(rollouts[index]) if 0 <= index < len(rollouts) else 0
    else:
        expected = len(read_json(path / "split.json").get("validation_ids", []))
    if not seed or len(seed) != expected:
        return {}, "pending"
    candidate_records = read_json(directory.parent / "candidates.json")
    candidates = [(seed, directory / "seed")]
    unknown_rejections = 0
    for candidate in directory.glob("*/val_scores.json"):
        if candidate.parent.name == "seed":
            continue
        instruction = candidate_instruction(candidate.parent, candidate_records)
        if instruction in rejected:
            continue
        scores = read_json(candidate)
        if set(scores) == set(seed) and all(isinstance(x, (float, int)) and math.isfinite(x) for x in scores.values()):
            # Invalid summaries are selection penalties, regardless of objective.
            log_penalty = objective == "log_probability" and all(
                score == LOG_PROBABILITY_FLOOR - 1.0 for score in scores.values())
            if log_penalty or any(
                    read_json(output).get("invalid") is True
                    for output in (candidate.parent / "outputs").glob("*.json")):
                if instruction is None:
                    unknown_rejections += 1
                else:
                    rejected[instruction] = {}
                continue
            candidates.append((scores, candidate.parent))
    best, best_directory = max(candidates, key=lambda item: sum(item[0].values()) / len(item[0]))

    def diagnostics(scores, candidate_directory):
        measured = read_json(candidate_directory / "meta.json").get("objective_scores") or {}
        if all(isinstance(measured.get(key), (float, int)) and math.isfinite(measured[key])
               for key in ("probability", "accuracy")):
            return measured
        if objective == "probability":
            return {"probability": sum(scores.values()) / len(scores),
                    "accuracy": sum(x > .5 for x in scores.values()) / len(scores)}
        # Clipped log scores cannot recover the original probabilities. Wait for
        # GEPA's separate diagnostics instead of labelling negative scores as p.
        return None

    seed_metrics = diagnostics(seed, directory / "seed")
    best_metrics = diagnostics(best, best_directory)
    if seed_metrics is None or best_metrics is None:
        return {}, "pending diagnostics"
    copied = sum(row.get("error_type") == "InstructionCopyError" for row in rejected.values())
    return {
        "search_objective": objective,
        "seed_objective_score": sum(seed.values()) / len(seed),
        "selected_objective_score": sum(best.values()) / len(best),
        "seed_preference_probability": seed_metrics["probability"],
        "selected_preference_probability": best_metrics["probability"],
        "seed_accuracy": seed_metrics["accuracy"],
        "selected_accuracy": best_metrics["accuracy"],
        "fully_evaluated_candidates": len(candidates),
        "summary_rejected_candidates": len(rejected) - copied + unknown_rejections,
        "instruction_rejected_candidates": copied,
    }, "so far"


def render(batch, now=None):
    now = now or datetime.now(timezone.utc)
    plan = read_json(batch / "plan.json")
    status = read_json(batch / "batch-status.json")
    request = read_json(batch / "stop-request.json")
    ack = read_json(batch / "stop-ack.json")
    acknowledged_stop = (bool(request) and ack.get("request") == request
                         and ack.get("decision") in {"stop", "review"}
                         and ack.get("blocked_run") == status.get("active_run"))
    specs = [spec for spec in plan.get("runs", []) if spec.get("stage") == "measurement"]
    if not specs:
        return f"No readable measurement plan in {batch}"
    paths = {spec["name"]: batch / spec["name"] for spec in specs}
    states = {name: read_json(path / "status.json").get("state", "pending") for name, path in paths.items()}
    complete = sum(state == "complete" for state in states.values())
    state = "stopped for review" if acknowledged_stop and ack.get("decision") == "review" else (
        "intentionally stopped" if acknowledged_stop else status.get("state", "unknown"))
    lines = [f"Batch: {batch.name} | {state} | measurements {complete}/{len(specs)} complete"]
    if acknowledged_stop:
        lines.append(ack.get("message", "Requested stop acknowledged before starting the next run."))
        if status.get("state") == "failed":
            lines.append("Legacy launcher recorded exit 75 as failed; stop-ack.json identifies this intentional stop.")
    elif request:
        lines.append(f"Stop requested after {request.get('after_run')}: if its final accuracy does not beat {request.get('reference_run')}.")
    active = None if acknowledged_stop else status.get("active_run")
    if active:
        child = read_json(batch / active / "status.json")
        active_events = read_events(batch / active / "events.jsonl")
        try:
            age = max(0, (now - datetime.fromisoformat(child["timestamp"])).total_seconds())
            age_text = f" | last event {age:.0f}s ago"
        except (KeyError, TypeError, ValueError):
            age_text = ""
        lines.append(f"Active: {active} | {child.get('state', 'pending')} | {child.get('stage', '?')}{age_text}")
        if child.get("message"):
            message = " ".join(child["message"].split())
            progress = f" ({child['index']}/{child['total']})" if "index" in child and "total" in child else ""
            lines.append(f"  {message[:180]}{progress}")
        if isinstance(child.get("elapsed_seconds"), (float, int)):
            lines.append(f"Run elapsed at last event: {child['elapsed_seconds'] / 60:.1f} min")
        for row in reversed(active_events):
            if "index" in row and "total" in row:
                lines.append(f"Last item: {row['stage']} | {row['message']} | {row['index']}/{row['total']}")
                break
            if "step" in row and "total_steps" in row:
                lines.append(f"Last update: optimizer step {row['step']}/{row['total_steps']} | batch loss {row['mean_loss']:.4f}")
                break
        memory = next((row for row in reversed(active_events) if "cuda_allocated_mib" in row and "cuda_reserved_mib" in row), None)
        if memory:
            lines.append(f"CUDA memory (last logged): {memory['cuda_allocated_mib'] / 1024:.2f} GiB allocated / "
                         f"{memory['cuda_reserved_mib'] / 1024:.2f} GiB reserved")
    lines.append("Post-training validation accuracy (R1, R2, ... are completed rounds):")
    for name, path in paths.items():
        values = rounds(path)
        scores = "; ".join(f"R{index + 1} {value['accuracy']:.1%} ({round(value['accuracy'] * value['examples'])}/{value['examples']})"
                           for index, value in sorted(values.items()) if value.get("examples"))
        lines.append(f"  {name:10} {states[name]:11} {scores or 'pending'}")
    pairs = []
    seeds = sorted({spec["config"]["seed"] for spec in specs})
    for seed in seeds:
        fixed, gepa = paths.get(f"fixed-{seed}"), paths.get(f"gepa-{seed}")
        if fixed and gepa:
            pairs.extend(f"seed {seed} R{index}: {delta:+.2f} pp" for index, delta in paired_deltas(fixed, gepa))
    lines.append("GEPA - fixed, matched rounds: " + ("; ".join(pairs) or "pending"))
    gepa_paths = [paths[spec["name"]] for spec in specs if spec["config"]["method"] == "gepa" and paths[spec["name"]].exists()]
    for path in gepa_paths:
        config = read_json(path / "config.json")
        for index in range(config.get("rounds", 0)):
            snapshot, label = search_snapshot(path, index)
            if snapshot:
                objective = snapshot.get("search_objective", "probability")
                seed_score = snapshot.get("seed_objective_score", snapshot["seed_preference_probability"])
                selected_score = snapshot.get("selected_objective_score", snapshot["selected_preference_probability"])
                lines.append(f"Search {path.name} R{index + 1} ({label}, frozen RM): "
                             f"{objective} objective {seed_score:.4f} -> {selected_score:.4f}; "
                             f"prob {snapshot['seed_preference_probability']:.4f} -> {snapshot['selected_preference_probability']:.4f}; "
                             f"accuracy {snapshot['seed_accuracy']:.1%} -> {snapshot['selected_accuracy']:.1%}; "
                             f"{snapshot['fully_evaluated_candidates']} fully scored candidates; "
                             f"{snapshot.get('summary_rejected_candidates', 0)} rejected for invalid summaries; "
                             f"{snapshot.get('instruction_rejected_candidates', 0)} rejected for copied instructions")
    if gepa_paths:
        path = gepa_paths[-1]
        events = read_events(path / "events.jsonl")
        reflections = sum(row.get("generation_kind") == "reflection" and "generated_tokens" in row for row in events)
        malformed = sum("Reflection returned no text updates;" in row.get("message", "") for row in events)
        summary_rejected = sum(row.get("stage") == "gepa.summary_rejection" for row in events)
        instruction_rejected = sum(row.get("stage") == "gepa.instruction_rejection" for row in events)
        caps = sum(row.get("generation_kind") == "summary" and bool(row.get("output_capped")) for row in events)
        trims = sum(row.get("stage") == "summary.normalize" and row.get("trimmed_words", 0) > 0 for row in events)
        lines.append(f"Diagnostics {path.name}: {reflections} reflections; {malformed} malformed proposals; "
                     f"{summary_rejected} candidates rejected for invalid summaries; "
                     f"{instruction_rejected} rejected for copied instructions; {caps} capped summaries; {trims} trimmed summaries")
        proposals = [row["message"].split("Proposed new text for summary_instructions:", 1)[1].strip()
                     for row in events if "Proposed new text for summary_instructions:" in row.get("message", "")]
        if proposals:
            lines.append("Latest proposed policy (inspect meaning): " + " ".join(proposals[-1].split())[:180])
            if proposals[-1].lstrip().startswith("##Summary"):
                lines.append("Check proposal: starts with ##Summary; may be a user summary instead of an extraction policy.")
    lines.append("Development validation only. Search probability gains do not imply accuracy gains; final test remains untouched.")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batch", nargs="?", help="Batch directory; default is the latest uf-p2-results batch.")
    parser.add_argument("--watch", nargs="?", const=10.0, type=float, metavar="SECONDS",
                        help="Refresh repeatedly (default: every 10 seconds). Ctrl-C stops only this monitor.")
    args = parser.parse_args()
    if args.watch is not None and (not math.isfinite(args.watch) or args.watch <= 0):
        parser.error("--watch must be a positive, finite number of seconds")
    if args.batch:
        batch = Path(args.batch).resolve()
    else:
        batches = sorted((ROOT / "outputs").glob("uf-p2-results-*"))
        if not batches:
            parser.error("No results batch found")
        batch = batches[-1]
    try:
        while True:
            if args.watch is not None and sys.stdout.isatty():
                print("\033[2J\033[H", end="")
            print(f"Updated: {datetime.now(timezone.utc).isoformat(timespec='seconds')}")
            print(render(batch), flush=True)
            if args.watch is None:
                return
            time.sleep(args.watch)
    except KeyboardInterrupt:
        print("\nMonitor stopped; experiment continues.")


if __name__ == "__main__":
    main()
