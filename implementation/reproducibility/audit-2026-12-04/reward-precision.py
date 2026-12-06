"""Replay archived PLUS-GEPA screens and full candidate choices without model inference.

Run with the project's Python and pass the implementation directory as the argument.
The comparison holds model outputs and all proposed instructions fixed.
"""
import argparse
from collections import Counter
import hashlib
from itertools import groupby
import json
import math
from pathlib import Path

import torch


def read(path):
    return json.loads(path.read_text())


def instruction_hash(text):
    return hashlib.sha256(text.encode()).hexdigest()


def search_rows(run):
    with (run / "generations.jsonl").open("rb") as f:
        for line in f:
            if b'"kind": "evaluation"' not in line:
                continue
            row = json.loads(line)
            if row["phase"] == "search":
                assert row["scored_pair"] == "reward"
                yield row


def replay_round(rows, run, index, ids):
    path = run / f"gepa-round-{index}"
    iteration_root = path / "iterations"
    candidates = [instruction_hash(c["summary_instructions"]) for c in read(path / "candidates.json")]
    iterations = {p.parent.name: read(p) for p in iteration_root.glob("*/meta.json")}
    rewards = torch.tensor([(row["chosen_reward"], row["rejected_reward"]) for row in rows], dtype=torch.float64)
    scores = {"archived": [row["search_score"] for row in rows]}
    m = rewards[:, 0] - rewards[:, 1]
    reference = torch.nn.functional.logsigmoid(m).clamp_min(-10).tolist()
    assert all(math.isclose(x, y, rel_tol=0, abs_tol=1e-14) for x, y in zip(scores["archived"], reference, strict=True))
    for key, dtype in (("fp32", torch.float32), ("bf16", torch.bfloat16)):
        typed = rewards.to(dtype)
        scores[key] = torch.nn.functional.logsigmoid(typed[:, 0] - typed[:, 1]).clamp_min(-10).double().tolist()
    cursor = 0

    def consume(instruction, batch):
        nonlocal cursor
        start = cursor
        end = cursor + len(batch)
        for row, example_id in zip(rows[start:end], batch, strict=True):
            assert row["example_id"] == example_id
            assert row["instruction_sha256"] == instruction
        cursor = end
        return {key: values[start:end] for key, values in scores.items()}

    averages = {key: {} for key in scores}

    def complete(iteration):
        idx = iteration["candidate_idx"]
        block = consume(candidates[idx], ids)
        for key, values in block.items():
            averages[key][idx] = sum(values) / len(values)
        assert math.isclose(averages["archived"][idx], iteration["avg_val_score"], rel_tol=0, abs_tol=1e-12)

    result = Counter(rounds=1, search_row_scores=len(rows), valid_screens=0, fp32_screen_changes=0,
                     bf16_screen_changes=0, fp32_winner_changes=0, bf16_winner_changes=0)
    complete(iterations.pop("seed"))
    for iteration in sorted(iterations.values(), key=lambda it: it["trace_i"]):
        ids_screen = [ids[p] for p in iteration["subsample_ids"]]
        assert len(ids_screen) == 3
        parent_id, = iteration["parent_iteration_ids"]
        parent_idx = 0 if parent_id == "seed" else iterations[parent_id]["candidate_idx"]
        before = consume(candidates[parent_idx], ids_screen)
        if iteration["accepted"] is None:
            assert iteration["subsample_scores_after"] is None
            continue
        proposed = (iteration_root / iteration["iteration_id"] / "components/summary_instructions.txt").read_text()
        after = consume(instruction_hash(proposed), ids_screen)
        assert before["archived"] == iteration["subsample_scores_before"]
        assert after["archived"] == iteration["subsample_scores_after"]
        assert iteration["accepted"] == (sum(after["archived"]) > sum(before["archived"]))
        result["valid_screens"] += 1
        for key in ("fp32", "bf16"):
            accepted = sum(after[key]) > sum(before[key])
            result[f"{key}_screen_changes"] += accepted != iteration["accepted"]
        if iteration["accepted"]:
            complete(iteration)
    assert cursor == len(rows)
    eligible = range(len(candidates))
    assert all(sorted(pool) == list(eligible) for pool in averages.values())
    original = read(run / f"search-{index}.json")["selected_candidate"]
    assert max(eligible, key=averages["archived"].__getitem__) == original
    for key in ("fp32", "bf16"):
        result[f"{key}_winner_changes"] += max(eligible, key=averages[key].__getitem__) != original
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("implementation", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    manifest = args.implementation / "plots/paper-runs.json"
    datasets, totals = {}, Counter()
    for spec in read(manifest)["runs"]:
        run = (manifest.parent / spec["path"]).resolve()
        ids = read(run / "rm-training.json")["rollout_ids"]
        metrics = read(run / "metrics.json")["rounds"]
        counts = Counter()
        for index, grouped in groupby(search_rows(run), key=lambda row: row["round"]):
            rows = list(grouped)
            assert index == counts["rounds"] and len(rows) == metrics[index]["metric_calls"]
            counts.update(replay_round(rows, run, index, ids[index]))
        assert counts["rounds"] == len(metrics) == len(ids)
        datasets[spec["dataset"]] = dict(counts)
        totals.update(counts)
    print(json.dumps({"scope": "CPU replay on archived seed-42 rewards and candidate sets; fixed proposals, original tie rule",
                      "pytorch": str(torch.__version__), "datasets": datasets, "totals": dict(totals)}, indent=2))


if __name__ == "__main__":
    main()
