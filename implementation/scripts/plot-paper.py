#!/usr/bin/env python3
"""Render paper figures from saved logs and verify completed checkpoints on CPU.

From implementation/:
  uv run --no-project --python .venv/bin/python --with matplotlib==3.11.2 \
    python scripts/plot-paper.py --preview

Omit --preview when all runs are complete. A manifest explicitly selects runs;
paths in it are relative to that manifest. --snapshot replays an exported input
snapshot even if the original run directories have since changed.
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiment.final_runs import PLUS_REFERENCES, collect_run, comparable_config, manifest_plan, saved_run_spec, validate_final_recipe  # noqa: E402
from experiment.data import verify_paper_data_hashes  # noqa: E402
from experiment.protocol import PAPER_EVALUATION_SOURCES  # noqa: E402
from experiment.test_scores import read_final_predictions, validate_evaluation_source  # noqa: E402


COLORS = {"uf-p-2": "#0072B2", "prism": "#D55E00", "uf-p-4": "#009E73"}
# Rows in the pinned PLUS train and test releases, before dropping the training tail.
RELEASED_ROWS = {"uf-p-2": (10000, 2000), "uf-p-4": (40000, 2000), "prism": (20000, 1000)}
PLUS_SOURCE = "https://arxiv.org/html/2507.13579v4"
CURVES = (
    "rm_accuracy_percent", "rm_loss", "objective_gain", "accuracy_gain_pp",
    "incoming_objective", "selected_objective",
    "incoming_accuracy_percent", "selected_accuracy_percent",
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def number(value, context, low=None, high=None):
    require(type(value) in (int, float) and math.isfinite(value),
            f"{context}: expected a finite number")
    require(low is None or value >= low, f"{context}: below {low}")
    require(high is None or value <= high, f"{context}: above {high}")
    return value


def trailing_mean(values, window):
    """Use only available preceding rounds, with a shorter window at the start."""
    require(type(window) is int and window >= 1, "Moving-average window must be positive")
    return [sum(values[max(0, i + 1 - window):i + 1]) / min(i + 1, window)
            for i in range(len(values))]


def read_artifact(path):
    raw = path.read_bytes()
    return json.loads(raw), hashlib.sha256(raw).hexdigest()


def checked_split(dataset, config, split, test_count):
    require(split["dataset"] == dataset and split["selection_source"] == "rollout"
            and split["evaluation_source"] in PAPER_EVALUATION_SOURCES and split["evaluation_pair"] == "eval"
            and split.get("test_used_for_selection", False) is False,
            f"{dataset}: unexpected split or selection metadata")
    train_rows, test_rows = RELEASED_ROWS[dataset]
    require(split["released_test_rows"] == test_count == test_rows and split["released_train_rows"] == train_rows
            and train_rows // config["rollout_batch_size"] == config["rounds"],
            f"{dataset}: expected the full training episode and test set")
    hashes = {f"{name}.jsonl": split[f"{name}_source_sha256"] for name in ("train", "test")}
    verify_paper_data_hashes(ROOT, dataset, hashes)
    return hashes


def check_curve_measurements(directory, rounds):
    with (directory / "events.jsonl").open("rb") as handle:
        updates = []
        for line in handle:
            if b"Optimizer step complete" in line:
                event = json.loads(line)
                if (event["stage"], event["message"]) == ("reward.train", "Optimizer step complete"):
                    updates.append(event)
    require(len(updates) == len(rounds), f"{directory}: optimizer-step count differs from the training curve")
    for index, (event, record) in enumerate(zip(updates, rounds, strict=True)):
        train = record["rm_train"]
        require(event["global_step"] == index + 1 and event["pairs"] == train["examples"] == 256
                and type(event["correct"]) is int and 0 <= event["correct"] <= event["pairs"]
                and event["correct"] / event["pairs"] == train["accuracy"] and event["mean_loss"] == train["loss"],
                f"{directory}, round {index + 1}: training curve differs from the optimizer step")
        search = json.loads((directory / f"search-{index}.json").read_bytes())
        state = json.loads((directory / f"gepa-round-{index}/gepa_state.json").read_bytes())
        require(record["search"] == search and record["metric_calls"] == state["total_metric_calls"],
                f"{directory}, round {index + 1}: search curve differs from the saved GEPA round")


def load_inputs(manifest):
    spec, manifest_hash = read_artifact(manifest)
    require(spec.get("schema_version") == 1 and spec.get("runs"), "Invalid run manifest")
    plan = manifest_plan(manifest, spec)
    planned = {entry["dataset"]: entry for entry in plan["runs"]} if plan else {}
    sources = []
    for entry in spec["runs"]:
        directory = (manifest.parent / entry["path"]).resolve()
        config, config_hash = read_artifact(directory / "config.json")
        metrics, metrics_hash = read_artifact(directory / "metrics.json")
        status, _ = read_artifact(directory / "status.json")
        if "test" in metrics and status["state"] == "complete":
            if plan:
                collect_run(planned[entry["dataset"]], root=Path(plan["root"]))
            elif "reward_arithmetic" in config:
                collect_run(saved_run_spec(directory, config, ROOT), root=ROOT)
            final = metrics["test"]
            split, _ = read_artifact(directory / "split.json")
            checked_split(entry["dataset"], config, split, final["examples"])
            last = config["rounds"] - 1
            if any((directory / f"evaluation-{index}.json").exists() for index in range(last)):
                raise ValueError(f"Expected final scoring after the last update in {directory}")
            predictions = read_final_predictions(directory, last)
            release_predictions(entry["dataset"], predictions, {
                "test_examples": final["examples"], "gepa_correct": round(final["accuracy"] * final["examples"]),
            })
            check_curve_measurements(directory, metrics["rounds"])
        sources.append({**entry, "path": str(directory), "config": config, "metrics": metrics,
                        "run_state": status["state"],
                        "sha256": {"config.json": config_hash, "metrics.json": metrics_hash}})
    return {"schema_version": 1, "captured_at": datetime.now(timezone.utc).isoformat(),
            "manifest": str(manifest), "manifest_sha256": manifest_hash, "runs": sources}


def check_shared_recipe(sources):
    # Dataset histories, target word limits and episode lengths legitimately differ.
    # Older launchers also saved checkpoints after each round.
    exclude = {"dataset", "rounds", "summary_task_version", "checkpoint_rounds", "vllm_python"}
    recipes = [{key: value for key, value in comparable_config(s["config"]).items() if key not in exclude}
               for s in sources]
    for recipe in recipes[1:]:
        differing = sorted(k for k in recipes[0].keys() | recipe.keys() if recipes[0].get(k) != recipe.get(k))
        require(not differing, f"Paper runs use different training recipes: {', '.join(differing)}")


def prepare_run(source, *, preview=False, window=5):
    """Check metric semantics before translating saved fields into figure data."""
    config, metrics = source["config"], source["metrics"]
    dataset = source["dataset"]
    require(dataset in COLORS, f"Unknown dataset: {dataset}")
    context = source["label"]
    validate_final_recipe(config, dataset)
    require(metrics.get("protocol") == "plus-paper"
            and metrics.get("selection_source") == "rollout"
            and metrics.get("evaluation_source") in PAPER_EVALUATION_SOURCES
            and metrics.get("evaluation_pair", "eval") == "eval"
            and metrics.get("test_used_for_selection", False) is False,
            f"{context}: expected rollout selection and final pairwise accuracy")
    planned = config["rounds"]
    records = metrics["rounds"]
    train_rows, test_rows = RELEASED_ROWS[dataset]
    require(type(planned) is int and planned == train_rows // config["rollout_batch_size"]
            and 0 < len(records) <= planned,
            f"{context}: invalid round count")
    rows = []
    for index, record in enumerate(records):
        where = f"{context}, round {index + 1}"
        require(record["round"] == index, f"{where}: missing, duplicate, or unordered round")
        require("validation" not in record and ("evaluation" not in record or index == planned - 1),
                f"{where}: evaluation is only expected at the final round")
        train, search = record["rm_train"], record["search"]
        require(train["examples"] == 256 and train["optimizer_steps"] == 1
                and train["global_step_before"] == index and train["global_step_after"] == index + 1,
                f"{where}: expected one 256-pair RM update")
        require(search["search_objective"] == "log_probability",
                f"{where}: inconsistent search objective")
        incoming = number(search["seed_objective_score"], where, -10, 0)
        selected = number(search["selected_objective_score"], where, -10, 0)
        gain = selected - incoming
        require(gain >= -1e-12, f"{where}: selected objective is below the incoming objective")
        incoming_accuracy = number(search["seed_accuracy"], where, 0, 1)
        selected_accuracy = number(search["selected_accuracy"], where, 0, 1)
        require(type(search["instruction_changed"]) is bool, f"{where}: invalid prompt-change flag")
        calls = record["metric_calls"]
        require(type(calls) is int and calls > 0, f"{where}: invalid metric-call count")
        rows.append({
            "dataset": dataset, "label": source["label"], "seed": config["seed"],
            "round": index + 1, "rm_pairs_before_round": index * 256,
            "training_pairs_seen": (index + 1) * 256,
            "rm_accuracy_percent": 100 * number(train["accuracy"], where, 0, 1),
            "rm_loss": number(train["loss"], where, 0),
            "incoming_objective": incoming, "selected_objective": selected,
            "objective_gain": gain,
            "incoming_accuracy_percent": 100 * incoming_accuracy,
            "selected_accuracy_percent": 100 * selected_accuracy,
            "accuracy_gain_pp": 100 * (selected_accuracy - incoming_accuracy),
            "instruction_changed": search["instruction_changed"], "metric_calls": calls,
        })
    for key in CURVES:
        for row, mean in zip(rows, trailing_mean([r[key] for r in rows], window), strict=True):
            row[key + "_smooth"] = mean

    final = metrics.get("test")
    # Older offline snapshots contain only the metrics captured at export time.
    state = source.get("run_state", "complete")
    if final is not None and state != "complete":
        require(preview, f"{context}: source run is {state}, so its test result is provisional")
        final = None
    if final is not None:
        require(len(records) == planned, f"{context}: final score attached to an incomplete run")
        last = records[-1].get("evaluation", {})
        for aggregate in (last, final):
            validate_evaluation_source(config, aggregate)
        require(final.get("scored_pair") == "eval", f"{context}: unexpected final evaluation target")
        count = final["examples"]
        require(count == test_rows,
                f"{context}: final evaluation must cover all {test_rows} pairs")
        accuracy = number(final["accuracy"], context, 0, 1)
        require(math.isclose(accuracy * count, round(accuracy * count), abs_tol=1e-8),
                f"{context}: accuracy does not correspond to an integer correct-pair count")
        require(last.get("examples") == count and last.get("scored_pair") == "eval"
                and last.get("accuracy") == accuracy,
                f"{context}: final-round evaluation and test summary disagree")
    complete = len(records) == planned and final is not None
    require(preview or complete,
            f"{context}: {len(records)}/{planned} rounds; final test result "
            f"{'present' if final else 'pending'}. Use --preview while training finishes.")
    return {"dataset": dataset, "label": source["label"], "seed": config["seed"],
            "planned_rounds": planned, "complete": complete, "rows": rows,
            "test": final, "plus": PLUS_REFERENCES[dataset]}


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def write_csv(path, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def final_results(runs):
    rows = []
    for run in runs:
        test = run["test"]
        reference = run["plus"]["accuracy_percent"]
        correct = round(test["accuracy"] * test["examples"]) if test else None
        accuracy = 100 * correct / test["examples"] if test else None
        rows.append({
            "dataset": run["dataset"], "seed": run["seed"], "complete": run["complete"],
            "completed_rounds": len(run["rows"]), "planned_rounds": run["planned_rounds"],
            "gepa_accuracy_percent": accuracy if test else "",
            "gepa_correct": correct if test else "",
            "test_examples": test["examples"] if test else "", "plus_accuracy_percent": reference,
            "gepa_minus_plus_pp": round(accuracy - reference, 4) if test else "",
            "plus_seeds": run["plus"]["seeds"], "plus_interval_95_pp": run["plus"]["interval_95_pp"],
        })
    return rows


def release_predictions(dataset, predictions, final):
    require(len(predictions) == final["test_examples"], f"{dataset}: incomplete prediction file")
    rows, correct = [], 0
    for i, row in enumerate(predictions, 1):
        expected_id = f"{dataset}/test/{i}"
        require(row["example_id"] == expected_id and row["scored_pair"] == "eval",
                f"{expected_id}: wrong prediction ID or pair")
        chosen = number(row["chosen_reward"], expected_id)
        rejected = number(row["rejected_reward"], expected_id)
        require(type(row["accuracy"]) in (int, float) and row["accuracy"] == int(chosen > rejected),
                f"{expected_id}: wrong prediction accuracy")
        correct += chosen > rejected
        rows.append({"dataset": dataset, "example_id": expected_id,
                     "chosen_reward": chosen, "rejected_reward": rejected})
    require(correct == final["gepa_correct"], f"{dataset}: final count differs from predictions")
    return rows


def export_release(output, snapshot, runs, window):
    finals = final_results(runs)
    predictions, sources = [], []
    for source, final in zip(snapshot["runs"], finals, strict=True):
        dataset = source["dataset"]
        path = Path(source["path"])
        raw, prediction_hash = read_artifact(path / "test-predictions.json")
        predictions.extend(release_predictions(dataset, raw, final))
        split, split_hash = read_artifact(path / "split.json")
        data_hashes = checked_split(dataset, source["config"], split, final["test_examples"])
        last = final["completed_rounds"] - 1
        instruction = (path / "selected-instruction.txt").read_bytes()
        require(instruction.strip() and instruction == (path / f"instruction-{last}.txt").read_bytes(),
                f"{dataset}: final instruction differs from the last round")
        sources.append({"dataset": dataset, "run_directory": os.path.relpath(path, ROOT / "outputs"),
                        "run_file_sha256": {**source["sha256"], "split.json": split_hash,
                                            "test-predictions.json": prediction_hash,
                                            "selected-instruction.txt": hashlib.sha256(instruction).hexdigest()},
                        "selected_instruction": instruction.decode("utf-8"),
                        "summary_task_version": source["config"]["summary_task_version"],
                        "final_reward_parameter_sha256": source["metrics"]["rounds"][last]["rm_train"]["parameter_sha256"],
                        "data_sha256": data_hashes})
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "test-rewards.csv", predictions)
    write_csv(output / "final-accuracy.csv", finals)
    write_csv(output / "training-curves.csv", [row for run in runs for row in run["rows"]])
    files = ("test-rewards.csv", "final-accuracy.csv", "training-curves.csv")
    write_json(output / "sources.json", {
        "manifest": os.path.relpath(snapshot["manifest"], ROOT),
        "manifest_sha256": snapshot["manifest_sha256"], "runs": sources,
        "plus_source": PLUS_SOURCE, "plus_references": PLUS_REFERENCES,
        "smoothing_window_rounds": window, "scored_pair": "eval",
        "correct_if": "chosen_reward > rejected_reward",
        "csv_sha256": {name: hashlib.sha256((output / name).read_bytes()).hexdigest() for name in files},
    })


def plotting_setup():
    # Keep the font cache writable in batch jobs and use a noninteractive backend.
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/cs329h-paper-matplotlib")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 8, "axes.labelsize": 8,
        "axes.titlesize": 9, "xtick.labelsize": 7, "ytick.labelsize": 7,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.linewidth": 0.6, "grid.linewidth": 0.4, "grid.alpha": 0.25,
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
        "savefig.facecolor": "white", "figure.facecolor": "white",
    })
    return plt, matplotlib.__version__


def curve(ax, rows, key, color, *, scale=1, linestyle="-"):
    xs = [r["round"] for r in rows]
    ax.plot(xs, [scale * r[key] for r in rows], color=color, alpha=0.25, lw=0.65)
    ax.plot(xs, [scale * r[key + "_smooth"] for r in rows], color=color,
            lw=1.45, linestyle=linestyle)


def panel_grid(plt, runs, nrows, width, preview):
    from matplotlib.ticker import MaxNLocator

    fig, axes = plt.subplots(nrows, len(runs), figsize=(width, 1.40 * nrows + 0.65),
                             sharex="col", sharey="row", squeeze=False)
    fig.subplots_adjust(left=0.13, right=0.985, bottom=0.11, top=0.88,
                        wspace=0.13, hspace=0.15)
    if preview:
        fig.text(0.985, 0.99, "PREVIEW", ha="right", va="top", color="#A33F24", fontsize=8)
    for col, run in enumerate(runs):
        title = run["label"]
        if not run["complete"]:
            title += f" ({len(run['rows'])}/{run['planned_rounds']})"
        axes[0, col].set_title(title, pad=7)
        for ax in axes[:, col]:
            ax.set_xlim(0, run["planned_rounds"])
            ax.xaxis.set_major_locator(MaxNLocator(4, integer=True))
            ax.yaxis.set_major_locator(MaxNLocator(4))
            ax.grid(axis="y")
            if len(run["rows"]) < run["planned_rounds"]:
                ax.axvspan(len(run["rows"]) + 0.5, run["planned_rounds"],
                           color="#EBEBEB", alpha=0.7, zorder=0)
        axes[-1, col].set_xlabel("Training round")
    return fig, axes


def training_figure(plt, runs, window, width, preview):
    from matplotlib.lines import Line2D

    fig, axes = panel_grid(plt, runs, 3, width, preview)
    for col, run in enumerate(runs):
        color = COLORS[run["dataset"]]
        curve(axes[0, col], run["rows"], "rm_accuracy_percent", color)
        curve(axes[1, col], run["rows"], "rm_loss", color)
        curve(axes[2, col], run["rows"], "objective_gain", color, scale=1000)
        for row, reference in enumerate([50, math.log(2), 0]):
            axes[row, col].axhline(reference, ls=":", color="#777777", lw=0.7, zorder=0)
    axes[0, 0].set_ylabel("RM training\naccuracy (%)")
    axes[1, 0].set_ylabel("RM pairwise loss\n(nats)")
    axes[2, 0].set_ylabel("Prompt gain\n($10^{-3}$ nats)")
    axes[2, 0].set_ylim(bottom=-0.15)
    handles = [Line2D([], [], color="#555555", lw=0.65, alpha=0.3, label="Per round"),
               Line2D([], [], color="#555555", lw=1.45, label=f"{window}-round trailing mean")]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.55, 0.99),
               ncol=2, frameon=False, fontsize=7)
    return fig


def search_figure(plt, runs, window, width, preview):
    from matplotlib.lines import Line2D

    fig, axes = panel_grid(plt, runs, 2, width, preview)
    for col, run in enumerate(runs):
        color = COLORS[run["dataset"]]
        for row, suffix in enumerate(["objective", "accuracy_percent"]):
            curve(axes[row, col], run["rows"], "incoming_" + suffix, "#777777", linestyle="--")
            curve(axes[row, col], run["rows"], "selected_" + suffix, color)
    axes[0, 0].set_ylabel("Search objective\n(nats)")
    axes[1, 0].set_ylabel("Rollout reward-pair\naccuracy (%)")
    handles = [Line2D([], [], color="#777777", ls="--", lw=1.45, label="Incoming prompt"),
               Line2D([], [], color="#222222", lw=1.45, label="Selected prompt")]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.55, 0.99),
               ncol=2, frameon=False, fontsize=7)
    return fig


def final_figure(plt, runs, width, preview):
    from matplotlib.lines import Line2D

    fig, ax = plt.subplots(figsize=(width, 2.45))
    fig.subplots_adjust(left=0.13, right=0.985, bottom=0.19, top=0.82)
    low, high = [], []
    for index, run in enumerate(runs):
        reference = run["plus"]
        mean = reference["accuracy_percent"]
        interval = reference["interval_95_pp"]
        ax.errorbar(index + 0.12, mean, yerr=interval, fmt="D", color="#777777",
                    ms=4.5, elinewidth=1, capsize=3)
        low.append(mean - (interval or 0))
        high.append(mean + (interval or 0))
        ax.annotate(f"{mean:.1f}", (index + 0.12, mean), xytext=(7, 0),
                    textcoords="offset points", va="center", fontsize=7, color="#666666")
        if run["test"] is not None:
            accuracy = 100 * run["test"]["accuracy"]
            ax.plot(index - 0.12, accuracy, "o", color=COLORS[run["dataset"]], ms=5)
            ax.annotate(f"{accuracy:.2f}", (index - 0.12, accuracy), xytext=(-7, 0),
                        textcoords="offset points", ha="right", va="center", fontsize=7)
            low.append(accuracy)
            high.append(accuracy)
        else:
            ax.text(index - 0.12, 0.08, "Pending", transform=ax.get_xaxis_transform(),
                    ha="center", color="#777777", fontsize=7)
    ax.set_xticks(range(len(runs)), [r["label"] for r in runs])
    ax.set_xlim(-0.5, len(runs) - 0.5)
    ax.set_ylim(min(low) - 2, max(high) + 2)
    ax.set_ylabel("Final test pairwise accuracy (%)")
    ax.grid(axis="y")
    handles = [Line2D([], [], marker="o", ls="", color="#222222", label="GEPA (frozen summarizer)"),
               Line2D([], [], marker="D", ls="", color="#777777", label="PLUS (PPO-trained summarizer)")]
    fig.legend(handles=handles, loc="upper center", ncol=2, frameon=False, fontsize=7)
    if preview:
        fig.text(0.985, 0.99, "PREVIEW", ha="right", va="top", color="#A33F24", fontsize=8)
    return fig


def captions(runs, window, preview):
    status = "; ".join(f"{r['label']}: {len(r['rows'])}/{r['planned_rounds']} rounds, "
                       f"test {'complete' if r['test'] else 'pending'}" for r in runs)
    prefix = f"PREVIEW. {status}. Shaded regions are unobserved rounds.\n\n" if preview else ""
    return prefix + (
        "training-curves: Co-adaptation of the reward model (RM) and summarization prompt. "
        "Columns show the three datasets, each with seed 42. Top: RM preference accuracy on "
        "each round's 256 train_* pairs. Middle: mean Bradley-Terry pairwise loss, "
        "-log sigmoid(r_chosen - r_rejected), on those same pairs. Both are recorded in "
        "the training forward pass before that round's optimizer step, using summaries "
        "generated with the incoming prompt. Bottom: the selected prompt's mean search "
        "objective minus the incoming prompt's objective on that round's 256 reward_* "
        "pairs, scored by the same pre-update RM. The search objective is "
        "max(-10, log sigmoid(r_chosen - r_rejected)); gains are displayed in thousandths "
        "of a nat. Incoming means the prompt carried into the current round. "
        f"Faint lines are raw round values; solid lines are {window}-round trailing means "
        "using the available prefix in the first rounds. Dotted reference lines mark "
        "50% accuracy, ln(2) loss, and zero prompt gain. One round corresponds to "
        "256 RM training-pair exposures and one optimizer step. The CSV field "
        "rm_pairs_before_round counts exposures before this round. The field "
        "training_pairs_seen includes this round's 256 pairs.\n\n"
        "search-diagnostics: Incoming and selected prompt scores on the current training "
        "rollout's reward_* pairs, before the RM update. Top: mean clipped log preference "
        "probability (higher is better). Bottom: preference accuracy. Faint solid lines "
        "show raw values for both prompts. The gray dashed line and the colored solid line "
        f"show {window}-round trailing means for the incoming and selected prompts, respectively. "
        "Selection maximizes log probability, so accuracy can decrease within a round.\n\n"
        "final-accuracy: Pairwise accuracy on eval_* pairs after the final training "
        "round. A row counts as correct when the reward for its preferred response strictly "
        "exceeds that for its rejected response. The circles show one GEPA run per dataset "
        "(seed 42). GEPA optimized the instructions for a frozen Qwen2.5-3B summarizer "
        "while the Qwen2.5-0.5B reward model trained on preference pairs. "
        "The diamonds show the published PLUS accuracies with PPO updates to the summarizer. "
        "The UF bars show the published "
        "two-sided 95% t-intervals across three PPO seeds (Table 1). "
        "PRISM is from Table 8, which does not state a seed count or interval. "
        "The differences are descriptive. Variation across GEPA training seeds and "
        "uncertainty in the between-method differences are unmeasured. "
        f"Source: {PLUS_SOURCE}\n"
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--manifest", type=Path, default=ROOT / "outputs/final-seed-42-reviewed/paper-runs.json")
    inputs.add_argument("--snapshot", type=Path, help="Replay a previously exported input-snapshot.json")
    outputs = parser.add_mutually_exclusive_group()
    outputs.add_argument("--output", type=Path, default=ROOT / "outputs/paper-figures")
    outputs.add_argument("--release", type=Path, metavar="DIRECTORY",
                        help="Verify the completed runs and export the paper CSVs and source hashes")
    parser.add_argument("--preview", action="store_true", help="Allow incomplete runs; write to OUTPUT/preview")
    parser.add_argument("--window", type=int, default=5, help="Trailing mean window in rounds (1 disables smoothing)")
    parser.add_argument("--width", type=float, default=5.5, help="Figure width in inches (default: NeurIPS text width)")
    parser.add_argument("--formats", nargs="+", choices=["pdf", "svg", "png"], default=["pdf", "svg", "png"])
    parser.add_argument("--dpi", type=int, default=300, help="PNG resolution")
    args = parser.parse_args(argv)
    try:
        require(args.window >= 1 and args.width > 0 and args.dpi > 0, "Window, width, and DPI must be positive")
        require(not args.release or not (args.snapshot or args.preview),
                "A numeric release requires completed run directories from a manifest")
        snapshot = (json.loads(args.snapshot.read_text()) if args.snapshot else load_inputs(args.manifest.resolve()))
        require(snapshot.get("schema_version") == 1 and snapshot.get("runs"), "Invalid input snapshot")
        check_shared_recipe(snapshot["runs"])
        runs = [prepare_run(source, preview=args.preview, window=args.window) for source in snapshot["runs"]]
        require(len({r["dataset"] for r in runs}) == len(runs), "Choose one run per dataset")
        output = (args.release or args.output).resolve()
        if args.preview:
            output /= "preview"
        for source in snapshot["runs"]:
            directory = Path(source["path"]).resolve()
            require(not output.is_relative_to(directory), "Choose a figure output outside the source run directories")
        if args.release:
            require({r["dataset"] for r in runs} == set(PLUS_REFERENCES),
                    "The paper results release requires all three datasets")
            export_release(output, snapshot, runs, args.window)
            print(f"Paper results and source hashes: {output}")
            return
    except (ValueError, KeyError, TypeError, OSError) as error:
        parser.error(str(error))

    plt, mpl_version = plotting_setup()
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "input-snapshot.json", snapshot)
    write_csv(output / "training-curves.csv", [row for run in runs for row in run["rows"]])
    final_rows = final_results(runs)
    write_csv(output / "final-accuracy.csv", final_rows)
    (output / "captions.txt").write_text(captions(runs, args.window, args.preview))
    figures = {
        "training-curves": training_figure(plt, runs, args.window, args.width, args.preview),
        "search-diagnostics": search_figure(plt, runs, args.window, args.width, args.preview),
        "final-accuracy": final_figure(plt, runs, args.width, args.preview),
    }
    for name, fig in figures.items():
        for extension in args.formats:
            fig.savefig(output / f"{name}.{extension}", dpi=args.dpi)
        plt.close(fig)
    write_json(output / "figure-metadata.json", {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "preview": args.preview, "window": args.window, "smoothing": "trailing mean; partial prefix windows",
        "width_inches": args.width, "dpi": args.dpi, "formats": args.formats,
        "matplotlib_version": mpl_version, "python_version": sys.version,
        "plus_references": PLUS_REFERENCES, "plus_source": PLUS_SOURCE, "runs": final_rows,
    })
    for run in runs:
        print(f"{run['label']}: {len(run['rows'])}/{run['planned_rounds']} rounds; "
              f"final test {'complete' if run['test'] else 'pending'}")
    print(f"Figures, data, captions, and input snapshot: {output}")


if __name__ == "__main__":
    main()
