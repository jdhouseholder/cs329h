"""Verify the saved training and evaluation traces of the reviewed seed-42 batch.

Run from the project root with
implementation/.venv/bin/python implementation/scripts/check-paper-runs.py.
An optional dataset argument selects one run. Only the saved RM is loaded, on CPU.
"""

import argparse
from collections import Counter, defaultdict, deque
from contextlib import redirect_stdout
import hashlib
import json
import math
from pathlib import Path
import shutil
import sys
import tempfile

if not __debug__:
    raise RuntimeError("Archive verification requires Python assertions. Run without -O.")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch
from gepa.strategies.instruction_proposal import InstructionProposalSignature, parse_proposal

from experiment import final_runs
from experiment.adapter import _summary_identity, reflection_record
from experiment.data import load_examples
from experiment.inference import prompt_seed, summary_sampling
from experiment.reflection import LEGACY_POLICY_PARSER, PAPER_POLICY_PARSER, final_policy_block
from experiment.scoring import LEGACY_REWARD_ARITHMETIC, pair_preference_scores
from experiment.summary import build_plus_summary_messages, normalize_plus_summary
from experiment.summary_cache import _run_identity, load_warmup_cache


def read(path):
    return json.loads(path.read_bytes())


def sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


def records(path):
    with path.open("rb") as handle:
        for number, line in enumerate(handle, 1):
            assert line.endswith(b"\n"), (path, number, "incomplete record")
            yield json.loads(line)


def external_draws(run, rows, seed, version):
    report = read(run / "summary-cache.json")
    draws = {}
    if report["sources"]:
        from transformers import AutoTokenizer

        identity = _run_identity(run)
        assert identity is not None
        config = read(run / "config.json")
        snapshot = read(run / "execution-inputs.json")["models"]["summarizer"]["path"]
        tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
        wanted = {_summary_identity(r.history_messages, seed, version)["summary_key"]: r for r in rows.values()}
        replay_sources = []
        for source in report["sources"]:
            original = Path(source["path"])
            path = run / "summary-cache-inputs" / original.parent.name / original.name
            if not path.is_file():
                path = original
            assert Path(read(path.parent / "config.json")["output"]) == original.parent
            assert _run_identity(path.parent) == identity, path
            replay_sources.append({**source, "path": str(path.resolve())})
            donor_train = set(read(path.parent / "split.json")["train_ids"])
            before = len(draws)
            for rec in records(path):
                if rec["kind"] != "summary" or not rec["valid"] or rec["instruction"] != seed:
                    continue
                key = rec["summary_key"]
                if key in wanted and key not in draws:
                    assert rec["phase"] in {"rollout", "search"} and rec["example_id"] in donor_train
                    history = wanted[key].history_messages
                    identity_fields = _summary_identity(history, seed, version)
                    assert all(rec[k] == v for k, v in identity_fields.items())
                    messages = build_plus_summary_messages(history, seed, version)
                    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
                    ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
                    assert len(ids) == rec["input_tokens"]
                    assert rec["sampling"] == dict(summary_sampling(config), seed=prompt_seed(config["seed"], ids))
                    assert rec["summary"] == normalize_plus_summary(
                        rec["raw_output"], preserve_unmarked_assistant=config.get("plus_actor_postprocessing", False))
                    draws[key] = (rec["history_sha256"], rec["instruction_sha256"], rec["summary"])
            assert len(draws) - before == source["reused_keys"], path
        # Exercise the current loader against exactly the historical sources.
        with tempfile.TemporaryDirectory() as directory:
            replay = Path(directory)
            for name in ("config.json", "provenance.json", "environment.freeze.txt", "execution-inputs.json"):
                shutil.copyfile(run / name, replay / name)
            roots = [Path(source["path"]).parent for source in replay_sources]
            loaded = load_warmup_cache(replay, list(rows.values()), seed, roots=roots)
            assert loaded == {key: fields[2] for key, fields in draws.items()}
            reproduced = read(replay / "summary-cache.json")
            assert reproduced["sources"] == replay_sources
            assert all(reproduced[k] == report[k] for k in ("reused_examples", "missing_examples"))
    return draws


def verify_selection(run, rounds, rollouts, incoming, scores, feedback, proposals, budget, reflection_size):
    for index, record in enumerate(rounds):
        path = run / f"gepa-round-{index}"
        candidates = [c["summary_instructions"] for c in read(path / "candidates.json")]
        search = read(run / f"search-{index}.json")
        assert search == record["search"]
        assert candidates[0] == record["rm_summary_instruction"] == incoming[index]
        iterations = {p.parent.name: read(p) for p in path.glob("iterations/*/meta.json")}
        averages = {}
        stream = scores[index]
        calls = 0

        def consume(instruction, row_ids):
            nonlocal calls
            calls += len(row_ids)
            values = []
            for row_id in row_ids:
                actual_instruction, actual_row, score = stream.popleft()
                assert (actual_instruction, actual_row) == (instruction, row_id), (run, index, row_id)
                values.append(score)
            return values

        def full_evaluation(meta):
            candidate = meta["candidate_idx"]
            measured = consume(sha(candidates[candidate]), rollouts[index])
            saved = read(path / "iterations" / meta["iteration_id"] / "val_scores.json")
            assert measured == [saved[str(i)] for i in range(len(rollouts[index]))]
            # Use GEPAState.get_program_average_val_subset's aggregation so
            # near-tied candidate rankings replay the actual selection rule.
            averages[candidate] = sum(measured) / len(measured)

        full_evaluation(iterations["seed"])
        screens = sorted((m for name, m in iterations.items() if name != "seed"), key=lambda m: m["trace_i"])
        assert len(feedback[index]) == len(proposals[index]) == search["proposal_attempts"]
        reflections = 0
        for j, meta in enumerate(screens):
            assert calls < budget and meta["trace_i"] == j
            parent_id, = meta["parent_iteration_ids"]
            parent = iterations[parent_id]["candidate_idx"]
            assert parent in averages
            assert len(meta["subsample_ids"]) == reflection_size
            assert all(type(k) is int and 0 <= k < len(rollouts[index]) for k in meta["subsample_ids"])
            sample = [rollouts[index][k] for k in meta["subsample_ids"]]
            before = consume(sha(candidates[parent]), sample)
            # GEPA counts the parent scores toward the budget and skips the
            # reflection entirely if every log-probability is exactly zero.
            proposed = None
            if any(value != 0 for value in before):
                assert reflections < len(feedback[index])
                assert feedback[index][reflections] == (sha(candidates[parent]), sample)
                proposed = proposals[index][reflections]
                reflections += 1
            if proposed is None:
                assert all(meta[key] is None for key in (
                    "accepted", "candidate_idx", "subsample_scores_before", "subsample_scores_after"
                ))
                continue
            after = consume(proposed, sample)
            assert before == meta["subsample_scores_before"] and after == meta["subsample_scores_after"]
            assert meta["accepted"] is (sum(after) > sum(before))
            if meta["accepted"]:
                assert proposed == sha(candidates[meta["candidate_idx"]])
                full_evaluation(meta)
            else:
                assert meta["candidate_idx"] is None
        assert reflections == search["proposal_attempts"]
        assert not stream and calls == record["metric_calls"] and calls >= budget
        assert set(averages) == set(range(len(candidates)))
        rejected = read(run / f"summary-rejections-{index}.json")
        eligible = [c for c in range(len(candidates)) if candidates[c] not in rejected]
        assert 0 in eligible and len(eligible) == search["fully_evaluated_candidates"]
        selected = max(eligible, key=averages.__getitem__)
        assert selected == search["selected_candidate"] and candidates[selected] == incoming[index + 1]
        assert math.isclose(averages[selected], search["selected_objective_score"], abs_tol=1e-12)


def parsed_policies(raw, capped, parser):
    if parser not in (LEGACY_POLICY_PARSER, PAPER_POLICY_PARSER):
        raise ValueError(f"Unknown saved reflection parser: {parser}")
    legacy = final_policy_block(raw, require_fence=capped)
    revised = final_policy_block(raw, require_fence=capped, explicit_boundaries=True)
    return (revised if parser == PAPER_POLICY_PARSER else legacy), legacy, revised


def verify_generations(run, config, rounds, rollouts, rows, predictions):
    version = config["summary_task_version"]
    memoized = config.get("summary_memoization", True)
    full_sequence = config.get("summary_extraction") == "plus_full_sequence"
    if full_sequence:
        from transformers import AutoTokenizer
        from experiment.summary import decode_plus_summary

        snapshot = read(run / "execution-inputs.json")["models"]["summarizer"]["path"]
        tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
    fresh_rows = defaultdict(deque)
    rollout_draws = {}
    incoming = [(run / "seed-instruction.txt").read_text().removesuffix("\n")]
    incoming += [(run / f"instruction-{i}.txt").read_text().removesuffix("\n") for i in range(len(rounds))]
    draws = external_draws(run, rows, incoming[0], version)
    external = set(draws)
    pending_fresh, used_external = set(), set()
    external_first_use = Counter()
    external_test_uses = 0
    pending_score = deque()
    allowed = [set(ids) for ids in rollouts]
    histories = {row_id: sha(json.dumps(r.history_messages, sort_keys=True, ensure_ascii=False))
                 for row_id, r in rows.items()}
    instruction_hashes = list(map(sha, incoming))
    scores, feedback, proposals = defaultdict(deque), defaultdict(list), defaultdict(list)
    use_counts, hit_counts, search_counts, rollout_counts = Counter(), Counter(), Counter(), Counter()
    parser_counts = Counter()
    reflection_size = config["reflection_minibatch_size"]
    recent_search = deque(maxlen=reflection_size)
    template = (run / "reflection-template.txt").read_text().removesuffix("\n")
    system = (run / "reflection-system.txt").read_text().removesuffix("\n")
    expected_messages = None
    final_ids = []
    last_phase = (-1, -1)
    for rec in records(run / "generations.jsonl"):
        kind, phase, i = rec["kind"], rec["phase"], rec["round"]
        position = (i, ("rollout", "search", "evaluation").index(phase))
        assert position >= last_phase and 0 <= i < len(rounds)
        last_phase = position
        if expected_messages is not None:
            assert kind == "reflection", (run, i, "missing reflection for preceding feedback")
        if kind in {"reflection", "reflection_feedback"}:
            assert phase == "search"
            if kind == "reflection_feedback":
                assert len(rec["example_ids"]) == reflection_size and set(rec["example_ids"]) <= allowed[i]
                feedback[i].append((sha(rec["instruction"]), rec["example_ids"]))
                assert [r["example_id"] for r in recent_search] == rec["example_ids"]
                examples = []
                for result in recent_search:
                    assert result["round"] == i and result["instruction_sha256"] == sha(rec["instruction"])
                    row = rows[result["example_id"]]
                    pair = row.reward_pair
                    examples.append(reflection_record({
                        "history": row.history_messages, "target_prompt": pair.prompt,
                        "chosen_response": pair.chosen, "rejected_response": pair.rejected, "output": result,
                    }))
                prompt = InstructionProposalSignature.prompt_renderer({
                    "current_instruction_doc": rec["instruction"], "dataset_with_feedback": examples,
                    "prompt_template": template,
                })
                expected_messages = [{"role": "system", "content": system}, {"role": "user", "content": prompt}]
                recent_search.clear()
            else:
                assert rec["input_messages"] == expected_messages, (run, i, "reflection input differs from rollout feedback")
                expected_messages = None
                parser_counts["attempts"] += 1
                raw = rec.get("raw_output")
                if isinstance(raw, str):
                    parser_counts["raw_draws"] += 1
                    capped = rec["output_capped"]
                    expected, legacy, revised = parsed_policies(
                        raw, capped, config.get("reflection_policy_parser", LEGACY_POLICY_PARSER))
                    assert expected == rec.get("final_policy") and (expected is not None) == rec["valid"], (run, i)
                    parser_counts["legacy_accepted"] += int(legacy is not None)
                    parser_counts["now_skipped"] += int(legacy is not None and revised is None)
                    parser_counts["newly_accepted"] += int(legacy is None and revised is not None)
                    parser_counts["changed_text"] += int(legacy is not None and revised is not None and revised != legacy)
                else:
                    assert rec.get("valid") is not True and rec.get("final_policy") is None
                policy = rec.get("final_policy")
                text = parse_proposal(InstructionProposalSignature, policy).require() if policy else None
                proposals[i].append(sha(text) if text is not None else None)
            continue
        row_id, key = rec["example_id"], rec["summary_key"]
        instruction = rec["instruction_sha256"]
        if phase == "evaluation":
            assert i == len(rounds) - 1 and row_id in predictions and instruction == instruction_hashes[-1]
        else:
            assert row_id in allowed[i]
            if phase == "rollout":
                assert instruction == instruction_hashes[i]
        assert rec["history_sha256"] == histories[row_id]
        if kind == "summary":
            ident = _summary_identity(rows[row_id].history_messages, rec["instruction"], version)
            assert all(rec[k] == v for k, v in ident.items()), (i, row_id, key)
            assert rec["valid"]
            if full_sequence:
                messages = build_plus_summary_messages(rows[row_id].history_messages, rec["instruction"], version)
                prompt_ids = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True)
                completion = rec["completion_token_ids"]
                assert len(prompt_ids) == rec["input_tokens"] and len(completion) == rec["generated_tokens"]
                assert rec["sampling"] == dict(summary_sampling(config), seed=prompt_seed(config["seed"], prompt_ids))
                expected_summary = decode_plus_summary(tokenizer, prompt_ids, completion,
                                                       max_new_tokens=config["summary_tokens"],
                                                       eos_token_id=tokenizer.eos_token_id)
            else:
                expected_summary = normalize_plus_summary(
                    rec["raw_output"], preserve_unmarked_assistant=config.get("plus_actor_postprocessing", False))
            assert rec["summary"] == expected_summary
            if memoized:
                assert key not in draws
                draws[key] = (rec["history_sha256"], instruction, rec["summary"])
                pending_fresh.add(key)
            else:
                fresh_rows[i, phase, row_id, key].append(rec["summary"])
        else:
            if memoized:
                assert draws[key] == (histories[row_id], instruction, rec["summary"]), (i, phase, kind, row_id)
            if kind == "summary_use":
                if memoized:
                    assert rec["cached"] == (key not in pending_fresh)
                    pending_fresh.discard(key)
                else:
                    assert rec["cached"] is False
                    if rec.get("source") == "rollout":
                        position = search_counts[i] + len(pending_score)
                        assert phase == "search" and position < len(rollouts[i])
                        assert row_id == rollouts[i][position] and instruction == instruction_hashes[i]
                        assert rollout_draws.pop((i, row_id, key)) == rec["summary"]
                    else:
                        assert fresh_rows[i, phase, row_id, key].popleft() == rec["summary"]
                        if not fresh_rows[i, phase, row_id, key]:
                            del fresh_rows[i, phase, row_id, key]
                        if phase == "rollout":
                            rollout_draws[i, row_id, key] = rec["summary"]
                if key in external and key not in used_external:
                    external_first_use[f"{phase} round {i}"] += 1
                    used_external.add(key)
                if phase == "evaluation" and key in external:
                    external_test_uses += 1
                use_counts[phase] += 1
                hit_counts[phase] += int(rec["cached"])
                if phase == "rollout":
                    assert row_id == rollouts[i][rollout_counts[i]]
                    rollout_counts[i] += 1
                else:
                    pending_score.append((i, phase, row_id, key, rec["summary"]))
            else:
                assert kind == "evaluation" and pending_score.popleft() == (i, phase, row_id, key, rec["summary"])
                margin = rec["chosen_reward"] - rec["rejected_reward"]
                assert rec["margin"] == margin
                values = pair_preference_scores(rec["chosen_reward"], rec["rejected_reward"], "log_probability",
                                                config.get("reward_arithmetic", LEGACY_REWARD_ARITHMETIC))
                assert all(rec[k] == v for k, v in values.items())
                if phase == "search":
                    assert rec["scored_pair"] == "reward"
                    recent_search.append(rec)
                    scores[i].append((instruction, row_id, rec["search_score"]))
                    search_counts[i] += 1
                else:
                    assert phase == "evaluation" and rec["scored_pair"] == "eval"
                    assert all(rec[k] == v for k, v in predictions[row_id].items())
                    final_ids.append(row_id)
    assert not pending_fresh and not pending_score and not fresh_rows and not rollout_draws and expected_messages is None
    assert [rollout_counts[i] for i in range(len(rounds))] == [len(ids) for ids in rollouts]
    assert [search_counts[i] for i in range(len(rounds))] == [r["metric_calls"] for r in rounds]
    assert final_ids == list(predictions) and use_counts["evaluation"] == len(predictions)
    verify_selection(run, rounds, rollouts, incoming, scores, feedback, proposals,
                     config["max_metric_calls"], reflection_size)
    return {"external_summary_keys_loaded": len(external), "external_summary_keys_used": len(used_external),
            "first_use_of_external_keys": dict(external_first_use), "external_test_uses": external_test_uses,
            "summary_uses": dict(use_counts), "reflection_parser_replay": dict(parser_counts),
            "cached_summary_uses": dict(hit_counts), "search_scores": sum(search_counts.values())}


def verify_events(run, rounds, rollouts, test_ids):
    milestones, prepared, test_order = [], [], []
    fingerprints = []
    allowed = [set(ids) for ids in rollouts]
    i = -1
    search_finished = False
    scored = Counter()
    for rec in records(run / "events.jsonl"):
        stage, message = rec["stage"], rec["message"]
        if (stage, message) == ("round", "Starting"):
            i = rec["index"] - 1
            milestones.append(("round", i))
            search_finished = False
        elif stage == "gepa.search":
            milestones.append(("search", rec["round"]))
            search_finished = True
        elif message == "Preparing RM summary":
            assert search_finished
            prepared.append(rec["example_id"])
        elif (stage, message) == ("reward.train", "Starting reward training"):
            assert prepared == rollouts[i] and rec["global_step"] == i
            prepared.clear()
            milestones.append(("train", i))
        elif (stage, message) == ("reward.train", "Optimizer step complete"):
            step = rounds[i]["rm_train"]
            assert rec["learning_rate"] == step["learning_rates_used"][0]
            assert rec["mean_loss"] == step["loss"] and rec["pairs"] == step["examples"]
            assert type(rec["correct"]) is int and 0 <= rec["correct"] <= rec["pairs"]
            assert rec["correct"] / rec["pairs"] == step["accuracy"]
            milestones.append(("step", rec["global_step"] - 1))
        elif (stage, message) == ("reward.fingerprint", "Reward-model parameter hash complete"):
            fingerprints.append(rec["sha256"])
        elif (stage, message) == ("evaluation", "Scoring preference pairs"):
            milestones.append(("test", i))
        elif (stage, message) == ("evaluation", "Scoring pair"):
            if search_finished:
                assert milestones[-1] == ("test", len(rounds) - 1)
                test_order.append(rec["example_id"])
            else:
                assert rec["example_id"] in allowed[i]
                scored[i] += 1
    expected = [(stage, r) for r in range(len(rounds)) for stage in ("round", "search", "train", "step")]
    assert milestones == expected + [("test", len(rounds) - 1)]
    assert test_order == test_ids and [scored[i] for i in range(len(rounds))] == [r["metric_calls"] for r in rounds]
    assert fingerprints == [read(run / "provenance.json")["reward_initial_sha256"],
                            *(r["rm_train"]["parameter_sha256"] for r in rounds)]


def audit(entry, manifest_path, spec=None):
    run = (manifest_path.parent / entry["path"]).resolve()
    dataset = entry["dataset"]
    config = read(run / "config.json")
    rounds = read(run / "metrics.json")["rounds"]
    if dataset != config["dataset"]:
        raise ValueError("Run dataset differs from the publication manifest")
    if spec is None:
        spec = final_runs.saved_run_spec(run, config, ROOT)
    collected = final_runs.collect_run(spec, root=ROOT)
    rollouts = read(run / "rm-training.json")["rollout_ids"]
    rows = {r.example_id: r for split in ("train", "test")
            for r in load_examples(ROOT / "data/upstream/data" / dataset / f"{split}.jsonl", dataset)}
    predictions = {r["example_id"]: r for r in read(run / "test-predictions.json")}
    trace = verify_generations(run, config, rounds, rollouts, rows, predictions)
    verify_events(run, rounds, rollouts, list(predictions))
    return {"dataset": dataset, "run": run.name, "rounds": len(rounds), **trace,
            "test_correct": collected["correct"], "test_rows": collected["examples"],
            "test_accuracy_percent": collected["accuracy_percent"], "final_rm_sha256": collected["final_reward_parameter_sha256"]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", nargs="?", choices=["uf-p-2", "uf-p-4", "prism"])
    parser.add_argument("--manifest", type=Path, default=ROOT / "outputs/final-seed-42-reviewed/paper-runs.json",
                        help="Paper-run manifest, including one prepared by run-final-results.sh")
    args = parser.parse_args()
    manifest_path = args.manifest.resolve()
    manifest = read(manifest_path)
    plan = final_runs.manifest_plan(manifest_path, manifest)
    specs = {spec["dataset"]: spec for spec in plan["runs"]} if plan else {}
    torch.set_num_threads(2)
    with redirect_stdout(sys.stderr):
        results = [audit(entry, manifest_path, specs.get(entry["dataset"])) for entry in manifest["runs"]
                   if args.dataset is None or entry["dataset"] == args.dataset]
    print(json.dumps(results, indent=2))
