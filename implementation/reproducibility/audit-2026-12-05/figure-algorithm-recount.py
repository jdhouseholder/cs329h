#!/usr/bin/env python3
"""Recount the Algorithm 1 and Figure 2-3 facts in paper/main.tex from raw GEPA per-row outputs.

Read-only and standard library only. From implementation/:
  python3 -B reproducibility/audit-2026-12-05/figure-algorithm-recount.py [RUN_DIR ...]
Without arguments it checks the archived November 24 runs.

Per round it recomputes, from gepa-round-N/iterations/*/outputs/*.json:
- each fully scored prompt's J_t = mean of max(-10, log sigmoid(margin)) over the 256 rollout rows,
  and its pairwise accuracy = mean(margin > 0);
- the selection (first index wins a tie) and compares it, J_t and accuracy with search-N.json;
- GEPA's strict-improvement screen on the three-row minibatch;
- that candidate 0 and the RM-update summaries both use the incoming prompt.
It reports how often the selected prompt changed, how often rollout accuracy fell,
the number of prompts fully scored per round and the range of row-score counts.
"""

import glob
import json
import math
import sys
from pathlib import Path

ARCHIVED = (
    "outputs/uf-p2-gepa-plus-paper-42-20261124T170331Z",
    "outputs/uf-p4-gepa-logp-sampled-50w-42-20261124T213346Z",
    "outputs/prism-gepa-logp-3b-42-20261124T075003Z",
)


def clipped_log_sigmoid(margin):
    softplus = max(-margin, 0.0) + math.log1p(math.exp(-abs(margin)))
    return max(-10.0, -softplus)


def load(path):
    return json.loads(Path(path).read_bytes())


def text(path):
    with open(path, encoding="utf-8", newline="") as handle:  # keep carriage returns
        value = handle.read()
    return value[:-1] if value.endswith("\n") else value


def check(run):
    run = Path(run)
    metrics, plan = load(run / "metrics.json"), load(run / "rm-training.json")
    incoming = text(run / "seed-instruction.txt")
    s = dict(rounds=0, changed=0, objective_gain=0, accuracy_down=0, accuracy_up=0, accuracy_same=0,
             full_scored=set(), stop_reasons=set(), row_scores=[], rejected_candidates=0, tied_maxima=0,
             screen_violations=0, selection_mismatch=0, value_mismatch=0, incoming_mismatch=0,
             wrong_rows=0, max_score_deviation=0.0, reflections=0, empty_reflections=0)
    for t, record in enumerate(metrics["rounds"]):
        directory = run / f"gepa-round-{t}"
        state, candidates = load(directory / "gepa_state.json"), load(directory / "candidates.json")
        search = load(run / f"search-{t}.json")
        s["rounds"] += 1
        s["row_scores"].append(state["total_metric_calls"])
        s["full_scored"].add(len(candidates))
        s["stop_reasons"].add(tuple(search["stop_reasons"]))
        s["rejected_candidates"] += search["summary_rejected_candidates"]
        s["reflections"] += search["proposal_attempts"]
        s["empty_reflections"] += search["invalid_proposals"]
        s["incoming_mismatch"] += (candidates[0]["summary_instructions"] != incoming) + \
            (record.get("rm_summary_instruction") != incoming)
        rows = set(plan["rollout_ids"][t])
        outputs = {}
        for meta_path in glob.glob(str(directory / "iterations/*/meta.json")):
            meta = load(meta_path)
            if meta.get("accepted") and meta.get("candidate_idx") is not None:
                outputs[meta["candidate_idx"]] = [load(p) for p in glob.glob(str(Path(meta_path).parent / "outputs/*.json"))]
            before, after = meta.get("subsample_scores_before"), meta.get("subsample_scores_after")
            if before is not None and after is not None and bool(meta.get("accepted")) != (sum(after) > sum(before)):
                s["screen_violations"] += 1
        if sorted(outputs) != list(range(len(candidates))):
            raise ValueError(f"{run.name} round {t}: missing per-row outputs for a fully scored prompt")
        objective, accuracy = [], []
        for index in range(len(candidates)):
            rows_out = outputs[index]
            if {o["example_id"] for o in rows_out} != rows or len(rows_out) != len(rows) \
                    or any(o["scored_pair"] != "reward" for o in rows_out):
                s["wrong_rows"] += 1
            for o in rows_out:
                s["max_score_deviation"] = max(s["max_score_deviation"],
                                               abs(clipped_log_sigmoid(o["margin"]) - o["search_score"]))
            objective.append(math.fsum(o["search_score"] for o in rows_out) / len(rows_out))
            accuracy.append(sum(o["margin"] > 0 for o in rows_out) / len(rows_out))
        best = max(objective)
        selected = objective.index(best)
        s["tied_maxima"] += objective.count(best) > 1
        s["selection_mismatch"] += selected != search["selected_candidate"]
        s["value_mismatch"] += not (math.isclose(objective[0], search["seed_objective_score"], abs_tol=1e-12)
                                    and math.isclose(objective[selected], search["selected_objective_score"], abs_tol=1e-12)
                                    and accuracy[0] == search["seed_accuracy"]
                                    and accuracy[selected] == search["selected_accuracy"])
        s["changed"] += candidates[selected]["summary_instructions"] != incoming
        s["objective_gain"] += objective[selected] > objective[0]
        s["accuracy_down"] += accuracy[selected] < accuracy[0]
        s["accuracy_up"] += accuracy[selected] > accuracy[0]
        s["accuracy_same"] += accuracy[selected] == accuracy[0]
        incoming = candidates[selected]["summary_instructions"]
    s["final_is_last_selection"] = text(run / "selected-instruction.txt") == incoming
    s["row_scores"] = [min(s["row_scores"]), max(s["row_scores"])]
    s["full_scored"], s["stop_reasons"] = sorted(s["full_scored"]), sorted(s["stop_reasons"])
    return s


def main(argv):
    total = dict(rounds=0, changed=0, accuracy_down=0, reflections=0, empty_reflections=0)
    for run in argv or ARCHIVED:
        stats = check(run)
        print(Path(run).name, json.dumps(stats))
        for key in total:
            total[key] += stats[key]
    print("TOTAL", json.dumps(total))


if __name__ == "__main__":
    main(sys.argv[1:])
