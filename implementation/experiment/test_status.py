"""Show checkpoint scores, matched partial scores, and selected prompts."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import statistics
import time

from experiment.run import ROOT
from experiment.test_scores import comparison_metadata, default_evaluation_output


def read_predictions(path):
    if not path.exists():
        return []
    if path.suffix == ".json":
        try:
            rows = json.loads(path.read_text())
        except json.JSONDecodeError:
            return []  # A concurrent writer has not finished the artifact.
        return rows if isinstance(rows, list) else []
    lines = path.read_text().splitlines()
    rows = []
    for index, line in enumerate(lines):
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            if index != len(lines) - 1:
                raise
            # A concurrent append may not yet have finished the final record.
    return rows


def score_line(name, rows):
    correct = sum(int(row["accuracy"]) for row in rows)
    probability = statistics.mean(row["probability"] for row in rows)
    return f"  {name:<12} {correct:>4}/{len(rows):<4}  accuracy={100 * correct / len(rows):6.2f}%  mean_probability={probability:.6f}"


def report(output, *, prompts=False):
    plan_path = output / "plan.json"
    if not plan_path.exists():
        return f"No test evaluation plan yet: {output}"
    plan = json.loads(plan_path.read_text())
    lines = [f"Checkpoint evaluation in {output}"]
    status_path = output / "status.json"
    if status_path.exists():
        status = json.loads(status_path.read_text())
        lines.append(f"Status: {status['state']} | {status['stage']} | {status['timestamp']}")
    groups = defaultdict(lambda: defaultdict(list))
    sources = [Path(path) for path in plan["runs"]]
    for source in sources:
        path = output / source.parent.name / source.name
        rows = read_predictions(path / "test-predictions.json") or read_predictions(path / "predictions.jsonl")
        if not rows:
            continue
        metrics_path = path / "metrics.json"
        metrics = json.loads(metrics_path.read_text()) if metrics_path.is_file() else {}
        label = "complete" if metrics_path.is_file() else "partial"
        lines.extend([f"{source.parent.name} / {source.name} [{label}]", score_line(source.name, rows)])
        config_path = source / "config.json"
        split_path = source / "split.json"
        config = json.loads(config_path.read_text()) if config_path.is_file() else metrics
        protocol = metrics.get("comparison_protocol")
        if config_path.is_file() and split_path.is_file():
            observed = comparison_metadata(source, config, json.loads(split_path.read_text()))["comparison_protocol"]
            if protocol is not None and protocol != observed:
                raise ValueError(f"Saved score protocol differs from its source run: {source}")
            protocol = observed
        if protocol is None or "seed" not in config or "method" not in config:
            continue
        if any(row.get("scored_pair", "reward") != protocol["evaluation_pair"] for row in rows):
            raise ValueError(f"Prediction targets differ from the reported comparison protocol: {source}")
        group = groups[source.parent, config["seed"], json.dumps(protocol, sort_keys=True)]
        group[config["method"]].append(rows)
    for (batch, seed, _), group in groups.items():
        if len(group["fixed"]) != 1 or len(group["gepa"]) != 1:
            continue
        matches = {method: group[method][0] for method in ("none", "fixed", "gepa") if len(group[method]) == 1}
        methods = tuple(matches)
        shared_ids = set.intersection(*({row["example_id"] for row in values} for values in matches.values()))
        if not shared_ids:
            continue
        shared = {method: [row for row in values if row["example_id"] in shared_ids]
                  for method, values in matches.items()}
        lines.append(f"MATCHED examples: {batch.name}, seed {seed}, n={len(shared_ids)}")
        lines.extend(score_line(method, shared[method]) for method in methods)
        delta = 100 * (statistics.mean(row["accuracy"] for row in shared["gepa"])
                       - statistics.mean(row["accuracy"] for row in shared["fixed"]))
        lines.append(f"  GEPA minus fixed: {delta:+.2f} percentage points")
    if prompts:
        for source in sources:
            # Final runs and batch attempts are not named by method; the saved config is authoritative.
            config_path = source / "config.json"
            if config_path.exists() and json.loads(config_path.read_text()).get("method") == "gepa":
                lines.extend([f"SELECTED PROMPT: {source}", (source / "selected-instruction.txt").read_text().strip()])
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", nargs="?", type=Path, default=default_evaluation_output(ROOT))
    parser.add_argument("--watch", type=float, help="Refresh interval in seconds; Ctrl-C stops only the monitor.")
    parser.add_argument("--prompts", action="store_true", help="Include each GEPA run's selected extraction instruction.")
    args = parser.parse_args()
    if args.watch is not None and args.watch <= 0:
        parser.error("--watch must be positive")
    try:
        while True:
            print(report(args.output.resolve(), prompts=args.prompts), flush=True)
            if args.watch is None:
                break
            time.sleep(args.watch)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
