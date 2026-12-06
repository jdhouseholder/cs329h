import json
import math
from pathlib import Path
import tempfile
import unittest

from experiment.status import paired_deltas, read_events, render, search_snapshot


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))


def make_run(root, method, *, state="running", ids=None, values=(.5,), seed=42):
    path = root / f"{method}-{seed}"
    save(path / "config.json", {"seed": seed, "method": method, "rounds": 2})
    save(path / "status.json", {"state": state})
    save(path / "split.json", {"validation_ids": ids or ["a", "b"]})
    save(path / "metrics.json", {"rounds": [{"round": i, "validation": {"accuracy": value, "examples": 2}}
                                             for i, value in enumerate(values)]})
    return path


class StatusTests(unittest.TestCase):
    def test_rollout_search_uses_current_training_count_instead_of_test_count(self):
        with tempfile.TemporaryDirectory() as directory:
            path = make_run(Path(directory), "gepa", ids=["test/1", "test/2", "test/3"])
            save(path / "config.json", {"selection_source": "rollout", "rounds": 1})
            save(path / "rm-training.json", {"rollout_ids": [["train/1", "train/2"]]})
            iterations = path / "gepa-round-0" / "iterations"
            save(iterations / "seed" / "val_scores.json", {"0": .51, "1": .51})
            save(iterations / "candidate" / "val_scores.json", {"0": .8, "1": .8})
            snapshot, state = search_snapshot(path, 0)
            self.assertEqual(state, "so far")
            self.assertEqual(snapshot["fully_evaluated_candidates"], 2)

    def test_live_log_search_uses_measured_diagnostics_and_excludes_negative_penalties(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = make_run(root, "gepa")
            save(path / "config.json", {"search_objective": "log_probability", "rounds": 1})
            iterations = path / "gepa-round-0" / "iterations"
            for name, probabilities in (("seed", (.99, .20)), ("balanced", (.58, .58))):
                save(iterations / name / "val_scores.json", {str(i): math.log(p) for i, p in enumerate(probabilities)})
                save(iterations / name / "meta.json", {"objective_scores": {
                    "probability": sum(probabilities) / 2, "accuracy": sum(p > .5 for p in probabilities) / 2,
                }})
            save(iterations / "invalid" / "val_scores.json", {"0": -11.0, "1": -11.0})
            snapshot, state = search_snapshot(path, 0)
            self.assertEqual(state, "so far")
            self.assertEqual(snapshot["search_objective"], "log_probability")
            self.assertEqual(snapshot["fully_evaluated_candidates"], 2)
            self.assertEqual(snapshot["summary_rejected_candidates"], 1)
            self.assertGreater(snapshot["selected_objective_score"], snapshot["seed_objective_score"])
            self.assertLess(snapshot["selected_preference_probability"], snapshot["seed_preference_probability"])
            self.assertEqual((snapshot["seed_accuracy"], snapshot["selected_accuracy"]), (.5, 1.0))
            save(root / "plan.json", {"runs": [{"name": "gepa-42", "stage": "measurement",
                                                "config": {"method": "gepa", "seed": 42}}]})
            output = render(root)
            self.assertIn("log_probability objective", output)
            self.assertIn("prob 0.5950 -> 0.5800", output)
            (iterations / "balanced" / "meta.json").unlink()
            self.assertEqual(search_snapshot(path, 0), ({}, "pending diagnostics"))

    def test_pairs_only_matching_completed_rounds_and_data(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            fixed = make_run(root, "fixed", state="complete", values=(.5, 1.0))
            gepa = make_run(root, "gepa", values=(1.0,))
            self.assertEqual(paired_deltas(fixed, gepa), [(1, 50)])
            save(gepa / "config.json", {"seed": 43})
            self.assertEqual(paired_deltas(fixed, gepa), [])
            save(gepa / "config.json", {"seed": 42})
            save(gepa / "split.json", {"validation_ids": ["c", "d"]})
            self.assertEqual(paired_deltas(fixed, gepa), [])

    def test_incomplete_json_and_failed_state_remain_visible(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = make_run(root, "gepa", state="failed", values=())
            save(root / "plan.json", {"runs": [{"name": "gepa-42", "stage": "measurement",
                                                "config": {"method": "gepa", "seed": 42}}]})
            save(root / "batch-status.json", {"state": "failed", "active_run": "gepa-42"})
            (path / "metrics.json").write_text('{"rounds": [')
            (path / "events.jsonl").write_text('{"generation_kind":"reflection","generated_tokens":20}\n{"unfinished":')
            output = render(root)
            self.assertIn("measurements 0/1 complete", output)
            self.assertIn("failed", output)
            self.assertIn("matched rounds: pending", output)
            self.assertIn("1 reflections", output)
            self.assertEqual(len(read_events(path / "events.jsonl")), 1)

    def test_live_search_reports_objective_gain_and_accuracy_loss_separately(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = make_run(root, "gepa")
            iterations = path / "gepa-round-0" / "iterations"
            save(iterations / "seed" / "val_scores.json", {"0": .51, "1": .51})
            save(iterations / "candidate" / "val_scores.json", {"0": .9, "1": .15})
            save(iterations / "partial" / "val_scores.json", {"0": 1.0})
            snapshot, state = search_snapshot(path, 0)
            self.assertEqual(state, "so far")
            self.assertEqual(snapshot["fully_evaluated_candidates"], 2)
            self.assertGreater(snapshot["selected_preference_probability"], snapshot["seed_preference_probability"])
            self.assertLess(snapshot["selected_accuracy"], snapshot["seed_accuracy"])

    def test_live_search_excludes_rejected_old_scores_and_penalties(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = make_run(root, "gepa")
            iterations = path / "gepa-round-0" / "iterations"
            save(iterations / "seed" / "val_scores.json", {"0": .51, "1": .51})
            save(iterations / "rejected-later" / "val_scores.json", {"0": .9, "1": .9})
            save(iterations / "rejected-later" / "meta.json", {"candidate_idx": 1})
            save(iterations.parent / "candidates.json", [
                {"summary_instructions": "seed"}, {"summary_instructions": "bad policy"},
            ])
            save(iterations / "usable" / "val_scores.json", {"0": .6, "1": .6})
            save(iterations / "penalty" / "val_scores.json", {"0": 0, "1": 0})
            save(iterations / "penalty" / "outputs" / "0.json", {"invalid": True})
            events = [
                {"stage": "round", "message": "Starting", "index": 1},
                {"stage": "gepa.summary_rejection", "instruction": "bad policy"},
            ]
            (path / "events.jsonl").write_text("\n".join(json.dumps(event) for event in events))
            snapshot, _ = search_snapshot(path, 0)
            self.assertEqual(snapshot["fully_evaluated_candidates"], 2)
            self.assertEqual(snapshot["selected_preference_probability"], .6)
            self.assertEqual(snapshot["summary_rejected_candidates"], 2)
            save(root / "plan.json", {"runs": [{"name": "gepa-42", "stage": "measurement",
                                                "config": {"method": "gepa", "seed": 42}}]})
            output = render(root)
            self.assertIn("2 fully scored candidates; 2 rejected for invalid summaries", output)
            self.assertIn("1 candidates rejected for invalid summaries", output)

    def test_summary_rejections_are_scoped_to_round_and_saved_after_search(self):
        with tempfile.TemporaryDirectory() as directory:
            path = make_run(Path(directory), "gepa")
            for index in range(2):
                iterations = path / f"gepa-round-{index}" / "iterations"
                save(iterations / "seed" / "val_scores.json", {"0": .51, "1": .51})
                save(iterations / "candidate" / "val_scores.json", {"0": .9, "1": .9})
                component = iterations / "candidate" / "components" / "summary_instructions.txt"
                component.parent.mkdir()
                component.write_text("same policy")
            events = [
                {"stage": "round", "message": "Starting", "index": 1},
                {"stage": "gepa.summary_rejection", "instruction": "same policy"},
                {"stage": "round", "message": "Starting", "index": 2},
            ]
            (path / "events.jsonl").write_text("\n".join(json.dumps(event) for event in events))
            self.assertEqual(search_snapshot(path, 0)[0]["fully_evaluated_candidates"], 1)
            self.assertEqual(search_snapshot(path, 1)[0]["fully_evaluated_candidates"], 2)
            save(path / "summary-rejections-1.json", {"same policy": {"error": "empty summary"}})
            self.assertEqual(search_snapshot(path, 1)[0]["fully_evaluated_candidates"], 1)


if __name__ == "__main__":
    unittest.main()
