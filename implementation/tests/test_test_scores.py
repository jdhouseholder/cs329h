"""Exercise saved-checkpoint test scoring with a real tiny CPU reward model."""

from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import shutil
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch

from test_models import write_tiny_model
from experiment import test_scores
from experiment.models import RewardModel
from experiment.run import fingerprint, write_json


class SavedSummaryCacheTests(unittest.TestCase):
    def test_fresh_scoring_never_reuses_a_summary_or_creates_a_cache(self):
        config = {"summarizer": "unused", "max_input_tokens": 256, "summary_tokens": 256,
                  "summary_memoization": False}
        history = [{"role": "user", "content": "past choice"}]
        backend = SimpleNamespace(summarize=Mock(side_effect=["first", "second", "third"]))
        with tempfile.TemporaryDirectory() as directory, patch("experiment.models.load_frozen_lm", return_value=backend):
            path = Path(directory) / "summary-cache"
            summarizer = test_scores.CachedSummarizer(config, path, "cpu")
            self.assertEqual(summarizer.summarize(history, "guide"), "first")
            self.assertEqual(summarizer.summarize_batch([history, history], "guide", contexts=[{}, {}]),
                             ["second", "third"])
            self.assertFalse(path.exists())

    def test_fixed_task_and_legacy_caches_do_not_share_outputs(self):
        config = {"protocol": "plus-paper", "summarizer": "unused", "max_input_tokens": 256,
                  "summary_tokens": 256}
        history = [{"role": "user", "content": "historical choices"}]
        backend = SimpleNamespace(summarize=Mock(side_effect=["legacy summary", "fixed-task summary"]))
        with tempfile.TemporaryDirectory() as directory, \
                patch.object(test_scores, "generation_runtime_identity", return_value={"model_revision": "pinned"}), \
                patch("experiment.models.load_frozen_lm", return_value=backend) as load:
            path = Path(directory)
            legacy = test_scores.CachedSummarizer(config, path, "cpu")
            self.assertEqual(legacy.summary_task_version, "legacy")
            self.assertEqual(legacy.summarize(history, "guidance"), "legacy summary")
            fixed = test_scores.CachedSummarizer(dict(config, summary_task_version="fixed-v1"), path, "cpu")
            self.assertNotEqual(fixed.path, legacy.path)
            self.assertEqual(fixed.summary_task_version, "fixed-v1")
            self.assertEqual(fixed.summarize(history, "guidance"), "fixed-task summary")
            explicit_legacy = test_scores.CachedSummarizer(dict(config, summary_task_version="legacy"), path, "cpu")
            self.assertEqual(explicit_legacy.path, legacy.path)
            self.assertEqual(explicit_legacy.summarize(history, "guidance"), "legacy summary")
            repeated = test_scores.CachedSummarizer(dict(config, summary_task_version="fixed-v1"), path, "cpu")
            self.assertEqual(repeated.summarize(history, "guidance"), "fixed-task summary")
            self.assertEqual(load.call_count, 2)
            self.assertEqual(load.call_args.args[0]["summary_task_version"], "fixed-v1")
            with patch("experiment.summary.PLUS_SUMMARY_TASK", "A changed immutable task."):
                changed = test_scores.CachedSummarizer(dict(config, summary_task_version="fixed-v1"), path, "cpu")
            self.assertNotEqual(changed.path, fixed.path)
            self.assertEqual(changed.cache, {})

    def test_interrupted_append_keeps_complete_records_and_corruption_still_fails(self):
        config = {"protocol": "plus-paper", "summarizer": "unused", "max_input_tokens": 256,
                  "summary_tokens": 256}
        history = [{"role": "user", "content": "historical choices"}]
        backend = SimpleNamespace(summarize=Mock(side_effect=["first summary", "second summary"]))
        with tempfile.TemporaryDirectory() as directory, redirect_stdout(io.StringIO()), \
                patch.object(test_scores, "generation_runtime_identity", return_value={"model_revision": "pinned"}), \
                patch("experiment.models.load_frozen_lm", return_value=backend):
            path = Path(directory)
            first = test_scores.CachedSummarizer(config, path, "cpu")
            self.assertEqual(first.summarize(history, "first guidance"), "first summary")
            complete = first.path.read_bytes()
            first.path.write_bytes(complete + b'{"key": "torn", "summ')
            reopened = test_scores.CachedSummarizer(config, path, "cpu")
            self.assertEqual(first.path.read_bytes(), complete)
            self.assertEqual(reopened.summarize(history, "first guidance"), "first summary")
            self.assertEqual(reopened.summarize(history, "second guidance"), "second summary")
            self.assertEqual(backend.summarize.call_count, 2)
            self.assertEqual(test_scores.CachedSummarizer(config, path, "cpu").cache, reopened.cache)
            first.path.write_bytes(b'{"key": "torn", "summ\n' + complete)
            with self.assertRaisesRegex(ValueError, "Malformed summary cache record 1"):
                test_scores.CachedSummarizer(config, path, "cpu")

    def test_runtime_revision_and_worker_source_changes_invalidate_saved_cache(self):
        config = {"protocol": "development", "summarizer": "unused", "max_input_tokens": 256,
                  "summary_tokens": 32, "generation_backend": "vllm"}
        with tempfile.TemporaryDirectory() as directory, \
                patch.object(test_scores, "generation_runtime_identity", return_value={"model_revision": "v1"}) as runtime:
            path = Path(directory)
            first = test_scores.CachedSummarizer(config, path, "cpu")
            runtime.return_value = {"model_revision": "v2"}
            self.assertNotEqual(first.path, test_scores.CachedSummarizer(config, path, "cpu").path)
            runtime.return_value = {"model_revision": "v1"}
            original = test_scores.fingerprint
            for name in ("inference.py", "vllm_worker.py"):
                with self.subTest(name=name), patch.object(test_scores, "fingerprint", side_effect=lambda p: "changed" if p.name == name else original(p)):
                    self.assertNotEqual(first.path, test_scores.CachedSummarizer(config, path, "cpu").path)

    def test_runtime_identity_requires_pinned_model_and_records_installed_packages(self):
        config = {"summarizer": "unused"}
        with patch("experiment.models.local_model_path", return_value=Path("/cache/snapshots/revision-a")):
            first = test_scores.generation_runtime_identity(config, "cpu")
            self.assertEqual(first["model_revision"], "revision-a")
            self.assertTrue(first["packages"])
            self.assertEqual(first, test_scores.generation_runtime_identity(config, "cpu"))
            self.assertEqual(first, json.loads(json.dumps(first)))
            worker = test_scores.generation_runtime_identity(dict(config, generation_backend="vllm"), "cuda")
            self.assertEqual(worker, json.loads(json.dumps(worker)))
        with patch("experiment.models.local_model_path", return_value=Path("/mutable/model")):
            self.assertNotEqual(test_scores.generation_runtime_identity(config, "cpu"),
                                test_scores.generation_runtime_identity(config, "cpu"))


class SavedTestScoresTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict("os.environ", {"CS329H_MLFLOW_ENABLED": "0"}))
        torch.set_num_threads(2)
        self.temporary = tempfile.TemporaryDirectory(prefix="cs329h-test-scores-")
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        source = self.root / "experiment"
        source.mkdir()
        for name in ("test_scores.py", "models.py", "summary.py", "adapter.py", "scoring.py", "data.py"):
            shutil.copyfile(test_scores.ROOT / "experiment" / name, source / name)
        self.run = self.root / "batch" / "none-42"
        self.run.mkdir(parents=True)
        self.data = self.root / "data/upstream/data/uf-p-2"
        self.data.mkdir(parents=True)
        history = ("The prompt was: `history`\n\nI chose this response: `chosen`\n\n"
                   "I rejected this response: `rejected`\n\nBased on this information, summarize. ##Summary")
        row = {"id": 1, "context_messages": [{"role": "user", "content": history}],
               "reward_prompt": "question", "chosen": "chosen brief", "rejected": "rejected verbose"}
        row.update(train_prompt="training question", train_chosen="training chosen", train_rejected="training rejected",
                   eval_prompt="test question", eval_chosen="test chosen", eval_rejected="test rejected")
        (self.data / "train.jsonl").write_text(json.dumps(row) + "\n")
        (self.data / "test.jsonl").write_text(json.dumps(row) + "\n" + json.dumps({**row, "id": 2}) + "\n")
        base = self.root / "base"
        write_tiny_model(base)
        with redirect_stdout(io.StringIO()):
            reward = RewardModel(str(base), device="cpu", max_length=256)
            reward.train_pairs([(None, "question", "chosen brief", "rejected verbose")], batch_size=1)
            chosen, rejected = reward.score(None, "question", "chosen brief", "rejected verbose")
            reward.save(self.run / "reward-model")
            parameters = reward.parameter_fingerprint()
        write_json(self.run / "config.json", {"dataset": "uf-p-2", "method": "none", "seed": 42,
                                              "rounds": 1, "max_reward_tokens": 256})
        write_json(self.run / "metrics.json", {"elapsed_seconds": 1,
                                               "rounds": [{"rm_train": {"parameter_sha256": parameters}}]})
        write_json(self.run / "status.json", {"state": "complete"})
        write_json(self.run / "split.json", {"test_source_sha256": fingerprint(self.data / "test.jsonl"),
                                             "released_test_rows": 2, "train_ids": ["uf-p-2/train/1"]})
        write_json(self.run / "validation-0.json", [{"example_id": "uf-p-2/train/1", "summary": "",
                                                    "chosen_reward": chosen, "rejected_reward": rejected}])
        (self.run / "selected-instruction.txt").write_text("Extract preferences.\n")

    def test_scores_all_official_rows_without_training_or_changing_the_source_run(self):
        originals = {p: fingerprint(p) for p in self.run.rglob("*") if p.is_file()}
        output = self.root / "test-results"
        with patch.object(test_scores, "ROOT", self.root), redirect_stdout(io.StringIO()), \
                patch.object(RewardModel, "train_pairs", side_effect=AssertionError("Evaluation must not train")):
            result = test_scores.score_run(self.run, output, {}, "cpu")
            # Older cached scores must acquire the same normalized metadata as
            # a newly scored checkpoint, without rerunning model inference.
            cached = dict(result)
            for key in ("rm_recipe", "comparison_protocol", "search_condition"):
                cached.pop(key)
            write_json(output / "batch/none-42/metrics.json", cached)
            repeated = test_scores.score_run(self.run, output, {}, "cpu")
        self.assertEqual(result, repeated)
        self.assertEqual(result["test_examples"], 2)
        self.assertEqual(result["search_objective"], "probability")
        self.assertEqual(result["mean_objective_score"], result["mean_preference_probability"])
        self.assertTrue(result["checkpoint_verified"])
        self.assertEqual(result["rm_recipe"]["rm_scheduler"], "constant")
        self.assertEqual(result["rm_recipe"]["warmup_epochs"], 1)
        predictions = test_scores.read_json(output / "batch/none-42/test-predictions.json")
        self.assertEqual([p["example_id"] for p in predictions], ["uf-p-2/test/1", "uf-p-2/test/2"])
        self.assertEqual(originals, {p: fingerprint(p) for p in self.run.rglob("*") if p.is_file()})

    def test_cli_rejects_output_overlap_before_modifying_the_source(self):
        originals = {p: fingerprint(p) for p in self.run.rglob("*") if p.is_file()}
        for output in (self.run, self.run / "scoring", self.run.parent.parent):
            with self.subTest(output=output), patch("sys.argv", [
                    "score-tests", str(self.run), "--device", "cpu", "--output", str(output)]), \
                    patch("sys.stderr", new_callable=io.StringIO), self.assertRaises(SystemExit):
                test_scores.main()
            self.assertFalse((output / "plan.json").exists())
            self.assertEqual(originals, {p: fingerprint(p) for p in self.run.rglob("*") if p.is_file()})

    def test_paper_checkpoint_replays_official_test_rows_and_records_no_warmup(self):
        self.paper_fixture()
        with patch.object(test_scores, "ROOT", self.root), redirect_stdout(io.StringIO()):
            result = test_scores.score_run(self.run, self.root / "test-results", {}, "cpu")
        self.assertEqual(result["rm_recipe"]["warmup_epochs"], 0)
        self.assertEqual(result["comparison_protocol"]["protocol"], "plus-paper")
        test_scores.aggregate(self.root, [result])
        report = test_scores.read_json(self.root / "results.json")
        self.assertEqual(report["runs"][0]["selection_source"], "rollout")
        self.assertEqual(report["checkpoint_selection"], "Saved final checkpoint and instruction")

    def paper_fixture(self, *, method="none", pair="reward"):
        config = test_scores.read_json(self.run / "config.json")
        config.update(protocol="plus-paper", rollout_batch_size=256, evaluation_pair=pair, method=method,
                      selection_source="rollout")
        write_json(self.run / "config.json", config)
        path = self.data / "test.jsonl"
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        rows.append({**rows[0], "id": 3})
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))
        split = test_scores.read_json(self.run / "split.json")
        split.update(test_source_sha256=fingerprint(path), released_test_rows=3,
                     selection_source="rollout")
        write_json(self.run / "split.json", split)
        original = test_scores.read_json(self.run / "validation-0.json")[0]
        scores = test_scores.pair_preference_scores(original["chosen_reward"], original["rejected_reward"], "probability")
        predictions = [{**original, "example_id": f"uf-p-2/test/{i + 1}",
                        "summary": "saved summary" if method != "none" else "", "scored_pair": pair,
                        "margin": original["chosen_reward"] - original["rejected_reward"], **scores} for i in range(3)]
        write_json(self.run / "evaluation-0.json", predictions)
        write_json(self.run / "test-predictions.json", predictions)
        metrics = test_scores.read_json(self.run / "metrics.json")
        aggregate = test_scores.prediction_metrics(predictions, "probability", pair)
        metrics["rounds"][-1]["evaluation"] = aggregate
        metrics["test"] = dict(aggregate)
        metrics.update(selection_source="rollout")
        write_json(self.run / "metrics.json", metrics)
        (self.run / "instruction-0.txt").write_text((self.run / "selected-instruction.txt").read_text())
        return predictions

    def test_cached_paper_score_rejects_changed_checkpoint_bytes_without_loading_models(self):
        self.paper_fixture()
        output = self.root / "cached-paper"
        with patch.object(test_scores, "ROOT", self.root), redirect_stdout(io.StringIO()):
            result = test_scores.score_run(self.run, output, {}, "cpu")
        self.assertTrue(result["checkpoint_verified"])
        weights = next((self.run / "reward-model").glob("*.safetensors"))
        with weights.open("ab") as handle:
            handle.write(b"changed after verification")
        with patch.object(test_scores, "ROOT", self.root), redirect_stdout(io.StringIO()), \
                patch("experiment.models.RewardModel", side_effect=AssertionError("Must fail before model loading")):
            with self.assertRaisesRegex(ValueError, "Evaluation inputs changed"):
                test_scores.score_run(self.run, output, {}, "cpu")

    def test_completed_replay_cannot_adopt_a_different_checkpoint_with_missing_provenance(self):
        self.paper_fixture()
        output = self.root / "cached-paper"
        destination = output / "batch/none-42"
        with patch.object(test_scores, "ROOT", self.root), redirect_stdout(io.StringIO()):
            test_scores.score_run(self.run, output, {}, "cpu")
            manifest = destination / "provenance.json"
            manifest.rename(destination / "previous-provenance.json")
            weights = next((self.run / "reward-model").glob("*.safetensors"))
            with weights.open("ab") as handle:
                handle.write(b"changed after verification")
            with self.assertRaisesRegex(ValueError, "provenance"):
                test_scores.score_run(self.run, output, {}, "cpu")
            self.assertFalse(manifest.exists())

    def test_cached_paper_result_verifies_the_reported_correct_count(self):
        self.paper_fixture()
        output = self.root / "cached-paper"
        with patch.object(test_scores, "ROOT", self.root), redirect_stdout(io.StringIO()):
            result = test_scores.score_run(self.run, output, {}, "cpu")
            write_json(output / "batch/none-42/metrics.json", dict(result, correct=result["correct"] + 1))
            with self.assertRaisesRegex(ValueError, "correct"):
                test_scores.score_run(self.run, output, {}, "cpu")

    def test_cached_scores_verify_run_identity_and_metrics_before_reuse(self):
        for paper in (False, True):
            if paper:
                self.paper_fixture()
            output = self.root / f"checked-cache-{paper}"
            destination = output / "batch/none-42"
            with patch.object(test_scores, "ROOT", self.root), redirect_stdout(io.StringIO()):
                record = test_scores.score_run(self.run, output, {}, "cpu")
                changes = {"method": "gepa", "seed": 43, "checkpoint_verified": 1,
                           "validation_replay_verified": not record["validation_replay_verified"],
                           "accuracy": record["accuracy"] + 0.2}
                if paper:
                    changes.update(replayed_examples=1, evaluation_mode="fresh_generation")
                with patch("experiment.models.RewardModel", side_effect=AssertionError("Must check cache first")):
                    for field, value in changes.items():
                        with self.subTest(paper=paper, field=field):
                            write_json(destination / "metrics.json", dict(record, **{field: value}))
                            with self.assertRaisesRegex(ValueError, field):
                                test_scores.score_run(self.run, output, {}, "cpu")

    def test_resumed_development_scores_validate_the_saved_prefix(self):
        output = self.root / "resume"
        destination = output / "batch/none-42"
        with patch.object(test_scores, "ROOT", self.root), redirect_stdout(io.StringIO()):
            test_scores.score_run(self.run, output, {}, "cpu")
            (destination / "metrics.json").unlink()
            partial = destination / "predictions.jsonl"
            full_predictions = test_scores.read_json(destination / "test-predictions.json")
            first = json.loads(partial.read_text().splitlines()[0])
            partial.write_bytes((json.dumps(first) + "\n").encode() + b'{"example_id":')
            test_scores.score_run(self.run, output, {}, "cpu")
            self.assertEqual(test_scores.read_json(destination / "test-predictions.json"), full_predictions)
            (destination / "metrics.json").unlink()
            partial.write_text(json.dumps(dict(first, accuracy=0.5)) + "\n")
            with self.assertRaisesRegex(ValueError, "accuracy"):
                test_scores.score_run(self.run, output, {}, "cpu")
            self.assertFalse((destination / "metrics.json").exists())

    def test_paper_score_rejects_instruction_different_from_final_round(self):
        self.paper_fixture()
        (self.run / "selected-instruction.txt").write_text("Different policy")
        with patch.object(test_scores, "ROOT", self.root), redirect_stdout(io.StringIO()), \
                patch("experiment.models.RewardModel", side_effect=AssertionError("Must fail before model loading")):
            with self.assertRaisesRegex(ValueError, "final-round instruction"):
                test_scores.score_run(self.run, self.root / "changed-policy", {}, "cpu")

    def test_paper_replay_never_regenerates_even_if_third_summary_would_change(self):
        predictions = self.paper_fixture(method="gepa", pair="eval")
        changed_generator = Mock(side_effect=["saved summary", "saved summary", "changed third summary"])
        saved_scores = (predictions[0]["chosen_reward"], predictions[0]["rejected_reward"])
        with patch.object(test_scores, "ROOT", self.root), redirect_stdout(io.StringIO()), \
                patch.object(test_scores, "CachedSummarizer", changed_generator), \
                patch.object(RewardModel, "score", return_value=saved_scores) as score:
            result = test_scores.score_run(self.run, self.root / "replay", {}, "cpu")
            cached = test_scores.score_run(self.run, self.root / "replay", {}, "cpu")
        self.assertEqual(cached, result)
        changed_generator.assert_not_called()
        self.assertEqual(score.call_count, 3)
        self.assertEqual([call.args for call in score.call_args_list],
                         [("saved summary", "test question", "test chosen", "test rejected")] * 3)
        self.assertEqual(result["accuracy"], predictions[0]["accuracy"])
        self.assertEqual(result["replayed_examples"], 3)
        self.assertEqual(result["evaluation_mode"], "saved_summary_replay")
        self.assertFalse(result["validation_replay_verified"])
        self.assertEqual(result["selection_source"], "rollout")
        self.assertEqual(result["result_role"], "final_checkpoint_evaluation")

    def test_paper_replay_accepts_empty_generated_summaries_without_using_baseline(self):
        predictions = self.paper_fixture(method="gepa", pair="eval")
        for row in predictions:
            row["summary"] = ""
        write_json(self.run / "evaluation-0.json", predictions)
        write_json(self.run / "test-predictions.json", predictions)
        saved_scores = (predictions[0]["chosen_reward"], predictions[0]["rejected_reward"])
        with patch.object(test_scores, "ROOT", self.root), redirect_stdout(io.StringIO()), \
                patch.object(test_scores, "CachedSummarizer", side_effect=AssertionError("Must replay saved text")), \
                patch.object(RewardModel, "score", return_value=saved_scores) as score:
            result = test_scores.score_run(self.run, self.root / "empty-replay", {}, "cpu")
        self.assertEqual(result["replayed_examples"], 3)
        self.assertEqual([call.args[0] for call in score.call_args_list], ["", "", ""])

    def test_paper_replay_no_summary_baseline_passes_none_to_reward_model(self):
        predictions = self.paper_fixture(method="none", pair="eval")
        saved_scores = (predictions[0]["chosen_reward"], predictions[0]["rejected_reward"])
        with patch.object(test_scores, "ROOT", self.root), redirect_stdout(io.StringIO()), \
                patch.object(RewardModel, "score", return_value=saved_scores) as score:
            test_scores.score_run(self.run, self.root / "baseline-replay", {}, "cpu")
        self.assertEqual([call.args[0] for call in score.call_args_list], [None, None, None])

    def test_paper_replay_rejects_changed_third_reward(self):
        predictions = self.paper_fixture()
        saved_scores = (predictions[0]["chosen_reward"], predictions[0]["rejected_reward"])
        with patch.object(test_scores, "ROOT", self.root), redirect_stdout(io.StringIO()), \
                patch.object(RewardModel, "score", side_effect=[saved_scores, saved_scores, (saved_scores[0] + .1, saved_scores[1])]):
            with self.assertRaisesRegex(ValueError, "checkpoint/uf-p-2/test/3"):
                test_scores.score_run(self.run, self.root / "bad-replay", {}, "cpu")

    def test_replay_checks_the_published_copy_even_when_reusing_cached_scores(self):
        predictions = self.paper_fixture()
        output = self.root / "replay"
        with patch.object(test_scores, "ROOT", self.root), redirect_stdout(io.StringIO()):
            test_scores.score_run(self.run, output, {}, "cpu")
            predictions[0]["summary"] = "A different draw"
            write_json(self.run / "test-predictions.json", predictions)
            with self.assertRaisesRegex(ValueError, "test predictions differ"):
                test_scores.score_run(self.run, output, {}, "cpu")

    def test_paper_replay_checks_full_coverage_order_targets_and_aggregates_before_model_loading(self):
        original = self.paper_fixture(pair="eval")
        mutations = {
            "missing": original[:2], "order": list(reversed(original)),
            "target": [*original[:2], dict(original[2], scored_pair="reward")],
            "margin": [*original[:2], dict(original[2], margin=100)],
        }
        for name, rows in mutations.items():
            with self.subTest(name=name):
                write_json(self.run / "evaluation-0.json", rows)
                write_json(self.run / "test-predictions.json", rows)
                with patch.object(test_scores, "ROOT", self.root), redirect_stdout(io.StringIO()), \
                        patch("experiment.models.RewardModel", side_effect=AssertionError("Must fail before model loading")):
                    with self.assertRaises(ValueError):
                        test_scores.score_run(self.run, self.root / name, {}, "cpu")
        write_json(self.run / "evaluation-0.json", original)
        write_json(self.run / "test-predictions.json", original)
        metrics = test_scores.read_json(self.run / "metrics.json")
        metrics["test"]["accuracy"] = .25
        write_json(self.run / "metrics.json", metrics)
        with patch.object(test_scores, "ROOT", self.root), redirect_stdout(io.StringIO()), \
                patch("experiment.models.RewardModel", side_effect=AssertionError("Must fail before model loading")):
            with self.assertRaisesRegex(ValueError, "aggregate/accuracy"):
                test_scores.score_run(self.run, self.root / "bad-aggregate", {}, "cpu")

    def test_log_probability_checkpoint_preserves_objective_and_separate_metrics(self):
        config = test_scores.read_json(self.run / "config.json")
        write_json(self.run / "config.json", dict(config, search_objective="log_probability"))
        with patch.object(test_scores, "ROOT", self.root), redirect_stdout(io.StringIO()):
            result = test_scores.score_run(self.run, self.root / "test-results", {}, "cpu")
        self.assertEqual(result["search_objective"], "log_probability")
        self.assertLess(result["mean_objective_score"], 0)
        self.assertGreater(result["mean_preference_probability"], 0)
        self.assertEqual(result["mean_objective_score"], result["mean_log_preference_probability"])

    def test_rejects_a_checkpoint_that_does_not_match_the_saved_final_weights(self):
        metrics = test_scores.read_json(self.run / "metrics.json")
        metrics["rounds"][0]["rm_train"]["parameter_sha256"] = "wrong checkpoint"
        write_json(self.run / "metrics.json", metrics)
        with patch.object(test_scores, "ROOT", self.root), redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex(ValueError, "differs from saved final weights"):
                test_scores.score_run(self.run, self.root / "test-results", {}, "cpu")

    def test_checkpoint_scoring_queues_multiple_uncached_histories(self):
        config = test_scores.read_json(self.run / "config.json")
        config.update(method="fixed", summarizer="unused", generation_backend="vllm",
                      max_input_tokens=256, summary_tokens=32, summary_batch_size=8)
        write_json(self.run / "config.json", config)
        path = self.data / "test.jsonl"
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        rows[1]["context_messages"][0]["content"] = rows[1]["context_messages"][0]["content"].replace(
            "`history`", "`other history`")
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))
        split = test_scores.read_json(self.run / "split.json")
        split["test_source_sha256"] = fingerprint(path)
        write_json(self.run / "split.json", split)
        validation = test_scores.read_json(self.run / "validation-0.json")
        validation[0]["summary"] = "brief"
        write_json(self.run / "validation-0.json", validation)
        seen = []

        class Summarizer:
            summary_batch_size = 8

            def __init__(self, *args):
                pass

            def summarize(self, history, instruction):
                return "brief"

            def summarize_batch(self, histories, instruction, *, contexts):
                seen.append([context["example_id"] for context in contexts])
                return ["brief"] * len(histories)

        scores = (validation[0]["chosen_reward"], validation[0]["rejected_reward"])
        with patch.object(test_scores, "ROOT", self.root), redirect_stdout(io.StringIO()), \
                patch.object(test_scores, "CachedSummarizer", Summarizer), \
                patch.object(RewardModel, "score", return_value=scores):
            result = test_scores.score_run(self.run, self.root / "batched-test", {}, "cpu")
        self.assertEqual(result["test_examples"], 2)
        self.assertEqual(seen, [["uf-p-2/test/1", "uf-p-2/test/2"]])

    def test_expanded_history_snapshot_is_used_for_validation_replay_and_test(self):
        from dataclasses import asdict
        from experiment.data import Pair, load_examples
        from experiment.history import directed_key
        from test_history import bundle_for

        shutil.copyfile(test_scores.ROOT / "experiment/history.py", self.root / "experiment/history.py")
        for name in ("train", "test"):
            path = self.data / f"{name}.jsonl"
            rows = [{**json.loads(line), "label": 4} for line in path.read_text().splitlines()]
            path.write_text("".join(json.dumps(row) + "\n" for row in rows))
        examples = load_examples(self.data / "train.jsonl", "uf-p-2") + load_examples(self.data / "test.jsonl", "uf-p-2")
        bundle = bundle_for(examples)
        extra = Pair("additional history", "extra preferred evidence", "extra rejected evidence")
        key = directed_key(extra)
        bundle["pairs"][key] = asdict(extra)
        bundle["persona_pairs"]["4"].append(key)
        for row in bundle["rows"].values():
            row["pair_ids"].append(key)
        snapshot = self.run / "history-bundle.json"
        write_json(snapshot, bundle)
        split = test_scores.read_json(self.run / "split.json")
        split.update(test_source_sha256=fingerprint(self.data / "test.jsonl"),
                     history={"sha256": fingerprint(snapshot)})
        write_json(self.run / "split.json", split)
        config = test_scores.read_json(self.run / "config.json")
        config.update(method="fixed", summarizer="unused", max_input_tokens=256, summary_tokens=32,
                      history_bundle="/missing/original/preparation.json")
        write_json(self.run / "config.json", config)
        with redirect_stdout(io.StringIO()):
            reward = RewardModel(str(self.run / "reward-model"), device="cpu", max_length=256, init_value_head=False)
            chosen, rejected = reward.score("brief", "question", "chosen brief", "rejected verbose")
        write_json(self.run / "validation-0.json", [{"example_id": "uf-p-2/train/1", "summary": "brief",
                                                    "chosen_reward": chosen, "rejected_reward": rejected}])
        seen = []

        class Summarizer:
            def __init__(self, *args):
                pass

            def summarize(self, history, instruction):
                seen.append(history)
                return "brief"

        with patch.object(test_scores, "ROOT", self.root), redirect_stdout(io.StringIO()), \
                patch.object(test_scores, "CachedSummarizer", Summarizer):
            result = test_scores.score_run(self.run, self.root / "expanded-test", {}, "cpu")
        self.assertEqual(result["test_examples"], 2)
        self.assertEqual(len(seen), 2)  # validation replay, then the shared test history (second row is cached)
        self.assertTrue(all("extra preferred evidence" in history[0]["content"] for history in seen))
        self.assertEqual(result["comparison_protocol"]["history_bundle_sha256"], fingerprint(snapshot))


class CompletedComparisonDiscoveryTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="cs329h-score-discovery-")
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)

    def batch(self, name, specs):
        batch = self.root / name
        batch.mkdir()
        plan = []
        for method, seed, state, stage, run_name in specs:
            run = batch / run_name
            run.mkdir()
            write_json(run / "status.json", {"state": state})
            plan.append({"name": run_name, "stage": stage,
                         "config": {"seed": seed, "method": method}})
        write_json(batch / "plan.json", {"runs": plan})
        return batch

    def test_discovers_pairs_without_waiting_for_optional_control_or_other_seeds(self):
        batch = self.batch("uf-p2-results-new", [
            ("fixed", 42, "complete", "repeatability", "gate-fixed-a"),
            ("none", 42, "running", "measurement", "none-42"),
            ("fixed", 42, "complete", "measurement", "fixed-42"),
            ("gepa", 42, "complete", "measurement", "gepa-42"),
            ("fixed", 43, "complete", "measurement", "fixed-43"),
            ("gepa", 43, "failed", "measurement", "gepa-43"),
        ])
        self.assertEqual(test_scores.completed_comparisons(self.root),
                         [batch / "fixed-42", batch / "gepa-42"])

    def test_retains_completed_optional_controls_and_orders_newest_batch_first(self):
        batches = []
        for name in ("uf-p2-results-20261110", "uf-p2-results-20261111"):
            batches.append(self.batch(name, [
                (method, 42, "complete", "measurement", f"{method}-42")
                for method in ("none", "fixed", "gepa")
            ]))
        self.assertEqual(test_scores.completed_comparisons(self.root),
                         [batch / f"{method}-42" for batch in reversed(batches)
                          for method in ("none", "fixed", "gepa")])

    def test_rejects_ambiguous_duplicate_completed_conditions(self):
        self.batch("uf-p2-results-duplicate", [
            ("fixed", 42, "complete", "measurement", "fixed-42"),
            ("gepa", 42, "complete", "measurement", "gepa-42"),
            ("gepa", 42, "complete", "measurement", "gepa-42-retry"),
        ])
        with self.assertRaisesRegex(ValueError, "Duplicate completed method/seed"):
            test_scores.completed_comparisons(self.root)


class TestScoreComparisonTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="cs329h-score-comparison-")
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        (self.root / "seed-instruction.txt").write_text("Shared original policy.\n")
        self.config = {"method": "fixed", "seed": 42, "epochs": 1, "rounds": 2,
                       "batch_size": 8, "learning_rate": 9e-6}
        self.split = {"train_ids": ["train/1", "train/2"], "validation_ids": ["train/3"],
                      "train_source_sha256": "train", "test_source_sha256": "test"}

    def record(self, method, name=None, *, seed=42, split=None, **overrides):
        config = {**self.config, "method": method, "seed": seed, **overrides}
        return {"batch": "outputs", "run": name or method, "method": method,
                "seed": seed, "accuracy": 0.6 if method == "gepa" else 0.5,
                **test_scores.comparison_metadata(self.root, config, split or self.split)}

    def aggregate(self, records):
        test_scores.aggregate(self.root, records)
        return test_scores.read_json(self.root / "results.json")

    def test_paper_artifacts_require_consistent_rollout_selection(self):
        config = {"protocol": "plus-paper", "selection_source": "rollout"}
        rollout = {"selection_source": "rollout"}
        self.assertEqual(test_scores.selection_metadata(config, rollout, rollout),
                         {"selection_source": "rollout", "result_role": "final_checkpoint_evaluation"})
        for invalid in ({}, {"selection_source": "test"}, {"selection_source": "validation"}):
            for split, metrics in ((invalid, rollout), (rollout, invalid)):
                with self.subTest(split=split, metrics=metrics), self.assertRaisesRegex(ValueError, "selection source"):
                    test_scores.selection_metadata(config, split, metrics)

    def test_rollout_metadata_rejects_conflicting_historical_flags_and_targets(self):
        config = {"protocol": "plus-paper", "selection_source": "rollout", "evaluation_pair": "eval"}
        valid = {"selection_source": "rollout"}
        with self.assertRaisesRegex(ValueError, "Conflicting selection source in config"):
            test_scores.selection_metadata(dict(config, test_used_for_selection=True), valid, valid)
        with self.assertRaisesRegex(ValueError, "Unknown saved evaluation pair"):
            test_scores.validated_predictions(dict(config, evaluation_pair="train"), [], [])
        for field, value in (("test_used_for_selection", True), ("evaluation_source", "training_holdout"),
                             ("evaluation_pair", "reward")):
            changed = {**valid, field: value}
            for split, metrics in ((valid, changed), (changed, valid)):
                with self.subTest(field=field, split=split), self.assertRaises(ValueError):
                    test_scores.selection_metadata(config, split, metrics)

    def test_aggregation_rejects_missing_or_conflicting_selection_sources(self):
        for source in (None, "test", "rollout"):
            record = self.record("gepa")  # Development selects on validation.
            if source is None:
                record.pop("selection_source")
            else:
                record["selection_source"] = source
            with self.subTest(source=source), self.assertRaisesRegex(ValueError, "selection source"):
                self.aggregate([record])

    def test_distinct_parsers_and_builtin_reflection_prompts_are_separate_search_conditions(self):
        prompt = self.root / "reflection-template.txt"
        prompt.write_text("First built-in template.\n")
        original = self.record("gepa")
        revised_parser = self.record("gepa", reflection_policy_parser="explicit-boundaries-v2")
        prompt.write_text("Second built-in template.\n")
        revised_template = self.record("gepa")
        result = self.aggregate([original, revised_parser, revised_template])
        self.assertEqual(len(result["summary"]), 3)

    def test_old_missing_schedule_fields_match_explicit_legacy_recipe(self):
        result = self.aggregate([self.record("fixed"),
                                 self.record("gepa", rm_scheduler="constant", warmup_epochs=1)])
        self.assertEqual(result["incompatible_comparisons"], [])
        self.assertAlmostEqual(result["paired_gepa_minus_fixed"][0]["gepa_minus_fixed_pp"], 10)

    def test_different_search_objectives_are_separate_conditions_with_shared_baseline(self):
        result = self.aggregate([self.record("fixed"), self.record("gepa", "legacy"),
                                 self.record("gepa", "logp", search_objective="log_probability")])
        self.assertEqual(result["incompatible_comparisons"], [])
        self.assertEqual(len(result["paired_gepa_minus_fixed"]), 2)
        gepa = [row for row in result["summary"] if row["method"] == "gepa"]
        self.assertEqual(len(gepa), 2)
        self.assertEqual({row["search_condition"]["search_objective"] for row in gepa},
                         {"probability", "log_probability"})

    def test_new_baseline_recipe_is_not_reported_as_matched_to_old_gepa(self):
        result = self.aggregate([
            self.record("fixed", rm_scheduler="plus", warmup_epochs=0, batch_size=128, rounds=1),
            self.record("gepa"),
        ])
        self.assertEqual(result["paired_gepa_minus_fixed"], [])
        self.assertEqual(set(result["incompatible_comparisons"][0]["differing_fields"]),
                         {"rm_scheduler", "warmup_epochs", "batch_size", "rounds"})

    def test_fixed_task_and_legacy_conditions_are_not_paired(self):
        self.config.update(protocol="plus-paper", selection_source="rollout")
        self.split.update(selection_source="rollout")
        fixed = self.record("fixed")
        gepa = self.record("gepa", summary_task_version="fixed-v1")
        result = self.aggregate([fixed, gepa])
        self.assertEqual(result["paired_gepa_minus_fixed"], [])
        self.assertEqual(set(result["incompatible_comparisons"][0]["differing_fields"]),
                         {"summary_task_version", "summary_task_template"})
        legacy = self.record("gepa", summary_task_version="legacy")
        self.assertEqual(self.aggregate([fixed, legacy])["incompatible_comparisons"], [])

    def test_same_counts_with_different_rows_or_starting_policy_are_incompatible(self):
        fixed = self.record("fixed")
        (self.root / "seed-instruction.txt").write_text("Different starting policy.\n")
        gepa = self.record("gepa", split={**self.split, "train_ids": ["train/2", "train/4"]})
        result = self.aggregate([fixed, gepa])
        self.assertEqual(result["paired_gepa_minus_fixed"], [])
        self.assertEqual(set(result["incompatible_comparisons"][0]["differing_fields"]),
                         {"train_ids_sha256", "seed_instruction_sha256"})

    def test_means_separate_recipes_and_reflection_conditions(self):
        current = self.record("gepa")
        saved = self.record("gepa", reflection_mode="scratchpad")
        self.assertEqual(current["search_condition"], saved["search_condition"])
        self.assertNotIn("reflection_mode", current["search_condition"])
        result = self.aggregate([
            self.record("gepa", "direct", reflection_mode="direct"),
            self.record("gepa", "cot", reflection_mode="scratchpad"),
            self.record("gepa", "plus", rm_scheduler="plus"),
        ])
        self.assertEqual(len(result["summary"]), 3)
        self.assertTrue(all(row["seeds"] == 1 and row["sample_sd_accuracy"] is None
                            for row in result["summary"]))
        with self.assertRaisesRegex(ValueError, "Duplicate seed"):
            self.aggregate([self.record("fixed", "attempt-a"), self.record("fixed", "attempt-b")])

    def test_missing_protocol_metadata_cannot_produce_a_matched_delta(self):
        fixed, gepa = self.record("fixed"), self.record("gepa")
        fixed.pop("comparison_protocol")
        result = self.aggregate([fixed, gepa])
        self.assertEqual(result["paired_gepa_minus_fixed"], [])
        self.assertEqual(result["incompatible_comparisons"][0]["differing_fields"],
                         ["comparison_protocol_missing"])


if __name__ == "__main__":
    unittest.main()
