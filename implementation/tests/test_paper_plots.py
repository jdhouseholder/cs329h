"""Protect figure semantics: stage, sign, units, completeness, and smoothing."""

from copy import deepcopy
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest


SCRIPT = Path(__file__).resolve().parents[1] / "scripts/plot-paper.py"
SPEC = importlib.util.spec_from_file_location("paper_plots", SCRIPT)
plots = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(plots)


def source():
    records = []
    for index in range(39):
        records.append({
            "round": index, "metric_calls": 2100,
            "rm_train": {"examples": 256, "optimizer_steps": 1,
                         "global_step_before": index, "global_step_after": index + 1,
                         "accuracy": 0.75, "loss": 0.6},
            "search": {"search_objective": "log_probability",
                       "seed_objective_score": -0.7 + (index % 2) / 10,
                       "selected_objective_score": -0.69 + (index % 2) / 10,
                       "seed_accuracy": 0.625, "selected_accuracy": 0.5,
                       "instruction_changed": True},
        })
    final = {"examples": 2000, "accuracy": 0.7, "scored_pair": "eval", "used_for_selection": False}
    records[-1]["evaluation"] = final.copy()
    del records[-1]["evaluation"]["used_for_selection"]
    return {
        "dataset": "uf-p-2", "label": "UF-P2", "path": "/unused/fixture",
        "config": {"dataset": "uf-p-2", "method": "gepa", "protocol": "plus-paper",
                   "selection_source": "rollout", "evaluation_pair": "eval",
                   "search_objective": "log_probability", "seed": 42,
                   "rollout_batch_size": 256, "batch_size": 256, "epochs": 1, "rounds": len(records),
                   "train_limit": 0, "validation_limit": 0, "validation_fraction": 0,
                   "rm_scheduler": "plus", "summarizer": "Qwen/Qwen2.5-3B-Instruct",
                   "reward_model": "Qwen/Qwen2.5-0.5B-Instruct", "max_input_tokens": 15360,
                   "max_reward_tokens": 16384, "device": "cuda", "generation_backend": "vllm",
                   "learning_rate": 9e-6, "max_proposals": 0, "reflection_minibatch_size": 3,
                   "max_metric_calls": 2090, "summary_tokens": 256, "reflection_tokens": 2048,
                   "summary_temperature": 1.0, "summary_top_p": 1.0, "summary_top_k": -1,
                   "reflection_temperature": 1.0, "reflection_top_p": 1.0, "reflection_top_k": -1,
                   "summary_task_version": "fixed-v1", "evaluate_test": True, "deterministic": True},
        "metrics": {"protocol": "plus-paper", "selection_source": "rollout",
                    "test_used_for_selection": False, "evaluation_source": "official_test",
                    "rounds": records, "test": final.copy()},
    }


class PaperPlotTests(unittest.TestCase):
    def test_stages_units_and_paired_gain(self):
        run = plots.prepare_run(source())
        first, second = run["rows"][:2]
        self.assertEqual([first["round"], second["round"]], [1, 2])
        self.assertEqual(second["training_pairs_seen"], 512)
        self.assertEqual([first["rm_pairs_before_round"], second["rm_pairs_before_round"]], [0, 256])
        self.assertEqual(first["rm_accuracy_percent"], 75)
        self.assertEqual(first["rm_loss"], 0.6)
        self.assertEqual(first["incoming_accuracy_percent"], 62.5)
        self.assertEqual(first["selected_accuracy_percent"], 50)
        self.assertEqual(first["accuracy_gain_pp"], -12.5)
        # Each gain uses its own round's incoming prompt/RM, not the first round.
        self.assertAlmostEqual(first["objective_gain"], 0.01)
        self.assertAlmostEqual(second["objective_gain"], 0.01)
        self.assertEqual(run["test"]["accuracy"], 0.7)
        self.assertTrue(run["complete"])

    def test_no_mixing_historical_and_revised_recipes(self):
        old = source()
        other = deepcopy(old)
        other["config"].update(output="/another", dataset="prism", rounds=78, summary_task_version="fixed-prism-v1")
        plots.check_shared_recipe([old, other])
        other["config"]["plus_actor_postprocessing"] = True
        with self.assertRaisesRegex(ValueError, "different training recipes.*plus_actor_postprocessing"):
            plots.check_shared_recipe([old, other])

    def test_smoothing_does_not_use_future_rounds_or_zero_padding(self):
        self.assertEqual(plots.trailing_mean([1, 3, 8, 100], 3), [1, 2, 4, 37])
        self.assertEqual(plots.trailing_mean([1, 3, 8], 1), [1, 3, 8])
        with self.assertRaises(ValueError):
            plots.trailing_mean([1], 0)

    def test_partial_run_requires_preview_and_has_no_final_score(self):
        item = source()
        item["metrics"]["rounds"] = item["metrics"]["rounds"][:1]
        del item["metrics"]["test"]
        with self.assertRaisesRegex(ValueError, "Use --preview"):
            plots.prepare_run(item)
        run = plots.prepare_run(item, preview=True)
        self.assertEqual(len(run["rows"]), 1)
        self.assertFalse(run["complete"])
        self.assertIsNone(run["test"])

    def test_complete_rounds_without_final_test_still_require_preview(self):
        item = source()
        del item["metrics"]["test"]
        with self.assertRaisesRegex(ValueError, "test result pending"):
            plots.prepare_run(item)

    def test_rejects_wrong_protocol_objective_or_test_selection(self):
        for section, key, value in [
            ("config", "protocol", "development"),
            ("config", "search_objective", "probability"),
            ("config", "evaluation_pair", "reward"),
            ("config", "test_used_for_selection", True),
            ("config", "max_reward_tokens", 1),
            ("metrics", "selection_source", "test"),
            ("metrics", "test_used_for_selection", True),
            ("metrics", "evaluation_source", "training"),
            ("metrics", "evaluation_pair", "reward"),
        ]:
            item = source()
            item[section][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                plots.prepare_run(item, preview=True)

    def test_live_figure_recounts_the_final_draw_before_using_aggregate_accuracy(self):
        dataset = "uf-p-2"
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            item = source()
            pins = json.loads((plots.ROOT / "reproducibility/data-sha256.json").read_text())
            split = {"dataset": dataset, "selection_source": "rollout", "evaluation_source": "evaluation_split",
                     "evaluation_pair": "eval", "released_test_rows": 2000, "released_train_rows": 10000,
                     **{f"{kind}_source_sha256": pins[f"data/{dataset}/{kind}.jsonl"] for kind in ("train", "test")}}
            predictions = [{"example_id": f"{dataset}/test/{i}", "chosen_reward": 0.0, "rejected_reward": 0.0,
                            "accuracy": 0.0, "scored_pair": "eval"} for i in range(1, 2001)]
            artifacts = {"manifest.json": {"schema_version": 1, "runs": [
                            {"dataset": dataset, "label": "UF-P2", "path": "."}]},
                         "config.json": item["config"], "metrics.json": item["metrics"], "split.json": split,
                         "status.json": {"state": "complete"},
                         "evaluation-38.json": predictions, "test-predictions.json": predictions}
            for name, value in artifacts.items():
                (path / name).write_text(json.dumps(value))
            with self.assertRaisesRegex(ValueError, "final count differs"):
                plots.load_inputs(path / "manifest.json")

    def test_unfinished_live_run_with_final_metrics_only_has_a_preview(self):
        item = source()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            manifest = path / "manifest.json"
            manifest.write_text(json.dumps({"schema_version": 1, "runs": [
                {"dataset": item["dataset"], "label": item["label"], "path": "."}]}))
            for name in ("config", "metrics"):
                (path / f"{name}.json").write_text(json.dumps(item[name]))
            for state in ("running", "failed", "interrupted"):
                with self.subTest(state=state):
                    (path / "status.json").write_text(json.dumps({"state": state}))
                    captured, = plots.load_inputs(manifest)["runs"]
                    with self.assertRaisesRegex(ValueError, state):
                        plots.prepare_run(captured)
                    preview = plots.prepare_run(captured, preview=True)
                    self.assertFalse(preview["complete"])
                    self.assertIsNone(preview["test"])
                    self.assertEqual(len(preview["rows"]), 39)

    def test_shortened_episode_cannot_be_published_as_a_completed_run(self):
        item = source()
        item["config"]["rounds"] = 2
        item["metrics"]["rounds"] = item["metrics"]["rounds"][:2]
        item["metrics"]["rounds"][-1]["evaluation"] = item["metrics"]["test"]
        with self.assertRaisesRegex(ValueError, "invalid round count"):
            plots.prepare_run(item)

    def test_published_curves_must_match_optimizer_steps_and_saved_searches(self):
        rounds = source()["metrics"]["rounds"][:2]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            updates = []
            for index, record in enumerate(rounds):
                updates.append({"stage": "reward.train", "message": "Optimizer step complete",
                                "global_step": index + 1, "pairs": 256, "correct": 192, "mean_loss": 0.6})
                (path / f"search-{index}.json").write_text(json.dumps(record["search"]))
                state_dir = path / f"gepa-round-{index}"
                state_dir.mkdir()
                (state_dir / "gepa_state.json").write_text(json.dumps({"total_metric_calls": 2100}))
            events = path / "events.jsonl"
            events.write_text("".join(json.dumps(update) + "\n" for update in updates))
            plots.check_curve_measurements(path, rounds)
            for section, field, value in [("rm_train", "accuracy", 191 / 256), ("rm_train", "loss", 0.5),
                                          ("search", "selected_accuracy", 1.0)]:
                changed = deepcopy(rounds)
                changed[0][section][field] = value
                with self.subTest(field=field), self.assertRaisesRegex(ValueError, "curve differs"):
                    plots.check_curve_measurements(path, changed)
            changed = deepcopy(rounds)
            changed[1]["metric_calls"] += 1
            with self.assertRaisesRegex(ValueError, "search curve differs"):
                plots.check_curve_measurements(path, changed)
            events.write_text(json.dumps(updates[0]) + "\n")
            with self.assertRaisesRegex(ValueError, "step count"):
                plots.check_curve_measurements(path, rounds)

    def test_rejects_missing_rounds_early_test_and_wrong_update_timing(self):
        base = source()
        invalid = deepcopy(base)
        invalid["metrics"]["rounds"][1]["round"] = 2
        early = deepcopy(base)
        early["metrics"]["rounds"][0]["evaluation"] = base["metrics"]["test"]
        timing = deepcopy(base)
        timing["metrics"]["rounds"][0]["rm_train"]["global_step_before"] = 1
        for item in (invalid, early, timing):
            with self.subTest(item=item), self.assertRaises(ValueError):
                plots.prepare_run(item)

    def test_rejects_nonfinite_and_reversed_objective_gain(self):
        for bad in (float("nan"), float("inf"), -0.8):
            item = source()
            item["metrics"]["rounds"][0]["search"]["selected_objective_score"] = bad
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                plots.prepare_run(item)

    def test_rejects_inconsistent_final_accuracy_or_partial_test_count(self):
        for key, value in [("accuracy", 0.6), ("examples", 1999), ("scored_pair", "reward"),
                           ("used_for_selection", True), ("test_used_for_selection", True),
                           ("selection_source", "test"), ("evaluation_source", "training_holdout")]:
            item = source()
            item["metrics"]["test"][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                plots.prepare_run(item)

    def test_prism_reference_states_no_seed_count(self):
        # PLUS Table 8 gives none; "otherwise, a single seed" belongs to Table 1, which has no PRISM column.
        reference = plots.PLUS_REFERENCES["prism"]
        self.assertIsNone(reference["seeds"])
        self.assertNotIn("single", reference["source"])
        caption = plots.captions([], 5, False)
        self.assertNotIn("single-seed", caption)
        self.assertIn("PRISM is from Table 8, which does not state a seed count", caption)

    def test_current_metrics_use_explicit_source_without_historical_booleans(self):
        item = source()
        item["metrics"]["evaluation_source"] = "evaluation_split"
        del item["metrics"]["test_used_for_selection"]
        del item["metrics"]["test"]["used_for_selection"]
        self.assertTrue(plots.prepare_run(item)["complete"])

    def test_release_recounts_strict_wins_and_exports_only_numeric_rewards_and_ids(self):
        predictions = [
            {"example_id": f"uf-p-2/test/{i}", "scored_pair": "eval", "summary": "private text",
             "chosen_reward": chosen, "rejected_reward": 1.0, "accuracy": int(chosen > 1)}
            for i, chosen in enumerate([2.0, 1.0, 0.0], 1)
        ]
        final = {"test_examples": 3, "gepa_correct": 1}
        exported = plots.release_predictions("uf-p-2", predictions, final)
        self.assertEqual(set(exported[0]), {"dataset", "example_id", "chosen_reward", "rejected_reward"})
        with self.assertRaisesRegex(ValueError, "final count"):
            plots.release_predictions("uf-p-2", predictions, dict(final, gepa_correct=2))
        with self.assertRaisesRegex(ValueError, "prediction ID"):
            plots.release_predictions("uf-p-2", list(reversed(predictions)), final)


if __name__ == "__main__":
    unittest.main()
