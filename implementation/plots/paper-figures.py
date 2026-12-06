#!/usr/bin/env python3
# /// script
# requires-python = "==3.12.*"
# dependencies = ["matplotlib==3.11.2"]
# ///
"""Render the paper figures from run logs or the released numeric data.

Run `uv run plots/paper-figures.py reproduce` to rebuild Table 2 and Figures 2–3
from the released CSVs in a fresh checkout.

Run loading, validation, CSVs, captions.txt and metadata all come from
plot-paper.py. Only the figure layout differs:

- Panel margins are fixed in inches, so the legend clears the column titles
  whatever the number of panel rows. Three-row figures keep their old geometry.
- search-diagnostics gains a bottom row with each round's change in rollout
  reward-pair accuracy (selected minus incoming prompt). Pass
  --without-accuracy-change for the earlier two-row layout.

From implementation/, with the same arguments as scripts/plot-paper.py:
  uv run --offline --no-project --python .venv/bin/python --with matplotlib==3.11.2 \
    python plots/paper-figures.py --output OUTPUT
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

sys.dont_write_bytecode = True  # leave the pinned scripts/ directory untouched
ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "scripts" / "plot-paper.py"
CHANGE_FLAG = "--without-accuracy-change"

_spec = importlib.util.spec_from_file_location("plot_paper", SOURCE)
plot = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(plot)

# Geometry of plot-paper.py's three-row figure, in inches.
_REFERENCE_HEIGHT = 3 * 1.40 + 0.65
HEADER = 0.12 * _REFERENCE_HEIGHT  # legend and column titles
FOOTER = 0.11 * _REFERENCE_HEIGHT  # tick labels and x-axis label
HSPACE = 0.15
PANEL = 0.77 * _REFERENCE_HEIGHT / (3 + 2 * HSPACE)

CHANGE_ROW = True
_original_panel_grid = plot.panel_grid
_original_captions = plot.captions
_original_write_json = plot.write_json


def panel_grid(plt, runs, nrows, width, preview):
    """plot-paper.panel_grid with fixed-inch header, footer and panel heights."""
    fig, axes = _original_panel_grid(plt, runs, nrows, width, preview)
    height = HEADER + FOOTER + PANEL * (nrows + (nrows - 1) * HSPACE)
    fig.set_size_inches(width, height)
    fig.subplots_adjust(bottom=FOOTER / height, top=1 - HEADER / height, hspace=HSPACE)
    return fig, axes


def search_figure(plt, runs, window, width, preview):
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    fig, axes = plot.panel_grid(plt, runs, 3 if CHANGE_ROW else 2, width, preview)
    for col, run in enumerate(runs):
        color = plot.COLORS[run["dataset"]]
        for row, suffix in enumerate(["objective", "accuracy_percent"]):
            plot.curve(axes[row, col], run["rows"], "incoming_" + suffix, "#777777", linestyle="--")
            plot.curve(axes[row, col], run["rows"], "selected_" + suffix, color)
        if CHANGE_ROW:
            ax, rows = axes[2, col], run["rows"]
            rounds = [r["round"] for r in rows]
            ax.bar(rounds, [r["accuracy_gain_pp"] for r in rows], width=0.8, color=color,
                   alpha=0.4, linewidth=0)
            ax.set_xlim(right=run["planned_rounds"] + 0.5)  # Show the full final bar.
            ax.plot(rounds, [r["accuracy_gain_pp_smooth"] for r in rows], color=color, lw=1.45)
            ax.axhline(0, ls=":", color="#777777", lw=0.7, zorder=0)
    axes[0, 0].set_ylabel("Search objective\n(nats)")
    axes[1, 0].set_ylabel("Rollout pairwise\naccuracy (%)")
    handles = [Line2D([], [], color="#777777", ls="--", lw=1.45, label="Incoming prompt"),
               Line2D([], [], color="#222222", lw=1.45, label="Selected prompt")]
    if CHANGE_ROW:
        axes[2, 0].set_ylabel("Accuracy change\n(pp)")
        handles.append(Patch(facecolor="#222222", alpha=0.4, linewidth=0, label="Per-round change"))
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.55, 0.99),
               ncol=len(handles), frameon=False, fontsize=7)
    return fig


def captions(runs, window, preview):
    text = _original_captions(runs, window, preview)
    if not CHANGE_ROW:
        return text
    edits = {
        "Bottom: preference accuracy.": "Middle: preference accuracy.",
        "Selection maximizes log probability, so accuracy can decrease within a round.":
            "Selection maximizes log probability, so accuracy can decrease within a round. "
            "Bottom: each round's accuracy change from the incoming to the selected prompt, in "
            f"percentage points (bars), with its {window}-round trailing mean (line).",
    }
    for old, new in edits.items():
        plot.require(text.count(old) == 1, f"{SOURCE.name} captions changed; update {Path(__file__).name}")
        text = text.replace(old, new)
    return text


def write_json(path, value):
    if Path(path).name == "figure-metadata.json":
        value = {**value, "layout_script": str(Path(__file__).resolve()),
                 "layout_script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                 "search_accuracy_change_row": CHANGE_ROW}
    _original_write_json(path, value)


def released_runs(directory):
    """Recount strict wins from test rewards and read the published per-round curves."""
    sources = json.loads((directory / "sources.json").read_text())
    for name in ("test-rewards.csv", "training-curves.csv"):
        digest = hashlib.sha256((directory / name).read_bytes()).hexdigest()
        plot.require(digest == sources["csv_sha256"][name], f"Release checksum mismatch for {name}")

    wins, totals = Counter(), Counter()
    with (directory / "test-rewards.csv").open(newline="") as handle:
        for row in csv.DictReader(handle):
            dataset = row["dataset"]
            totals[dataset] += 1
            wins[dataset] += float(row["chosen_reward"]) > float(row["rejected_reward"])

    curves = defaultdict(list)
    with (directory / "training-curves.csv").open(newline="") as handle:
        for row in csv.DictReader(handle):
            curves[row["dataset"]].append(row)

    runs = []
    for entry in sources["runs"]:
        dataset = entry["dataset"]
        records = curves[dataset]
        rows = []
        for record in records:
            point = {"round": int(record["round"])}
            for key in plot.CURVES:
                point[key] = float(record[key])
                point[key + "_smooth"] = float(record[key + "_smooth"])
            rows.append(point)
        runs.append({
            "dataset": dataset, "label": records[0]["label"], "seed": int(records[0]["seed"]),
            "rows": rows, "planned_rounds": len(rows), "complete": True,
            "test": {"examples": totals[dataset], "accuracy": wins[dataset] / totals[dataset]},
            "plus": sources["plus_references"][dataset],
        })
    return runs, sources["smoothing_window_rounds"]


def reproduce(output):
    """Write the paper's accuracy table and two quantitative figures on CPU."""
    directory = ROOT / "plots" / "paper-results"
    plot.require(not output.resolve().is_relative_to(directory), "Choose an output directory outside the released inputs")
    runs, window = released_runs(directory)
    results = plot.final_results(runs)
    plt, _ = plot.plotting_setup()
    output.mkdir(parents=True, exist_ok=True)
    plot.write_csv(output / "final-accuracy.csv", results)
    for name, render in (("training-curves", plot.training_figure), ("search-diagnostics", search_figure)):
        fig = render(plt, runs, window, 5.5, False)
        fig.savefig(output / f"{name}.pdf", dpi=300, metadata={"CreationDate": None})
        plt.close(fig)
    for run, result in zip(runs, results, strict=True):
        print(f"{run['label']}  {result['gepa_correct']:,}/{result['test_examples']:,}  "
              f"({result['gepa_accuracy_percent']:.2f}%)")
    print(f"Wrote Table 2 and Figures 2–3 to {output}")


def main(argv=None):
    global CHANGE_ROW
    argv = list(sys.argv[1:] if argv is None else argv)
    CHANGE_ROW = CHANGE_FLAG not in argv
    plot.panel_grid = panel_grid
    plot.search_figure = search_figure
    plot.captions = captions
    plot.write_json = write_json
    if argv[:1] == ["reproduce"]:
        parser = argparse.ArgumentParser(prog="paper-figures.py reproduce",
                                         description="Rebuild Table 2 and Figures 2–3 from the committed CSVs.")
        parser.add_argument("--output", type=Path, default=ROOT / "outputs" / "paper-reproduction")
        reproduce(parser.parse_args(argv[1:]).output)
        return
    plot.main([arg for arg in argv if arg != CHANGE_FLAG])


if __name__ == "__main__":
    main()
