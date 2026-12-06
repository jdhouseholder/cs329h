"""Saved-summary crossover checks using real tiny local reward checkpoints."""

import argparse
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from test_models import write_tiny_model
from experiment import crossover
from experiment.data import load_examples
from experiment.models import RewardModel


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


class CrossoverTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict("os.environ", {"CS329H_MLFLOW_ENABLED": "0"}))
        torch.set_num_threads(2)
        torch.manual_seed(42)
        self.temp = tempfile.TemporaryDirectory(prefix="cs329h-crossover-test-")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.test_path = self.root / "data/upstream/data/uf-p-2/test.jsonl"
        self.test_path.parent.mkdir(parents=True)
        history = ("The prompt was: `history`\n\nI chose this response: `chosen`\n\n"
                   "I rejected this response: `rejected`\n\nBased on this information, summarize. ##Summary")
        rows = []
        for index in range(2):
            row = {"id": index + 1, "context_messages": [{"role": "user", "content": history}],
                   "reward_prompt": "word10", "chosen": "chosen brief", "rejected": "rejected verbose"}
            for prefix in ("train_", "eval_"):
                row.update({prefix + "prompt": row["reward_prompt"], prefix + "chosen": row["chosen"],
                            prefix + "rejected": row["rejected"]})
            rows.append(row)
        self.test_path.write_text("".join(json.dumps(row) + "\n" for row in rows))
        base = self.root / "base"
        write_tiny_model(base)
        self.examples = load_examples(self.test_path, "uf-p-2")
        self.expected = {}
        for index, label in enumerate(crossover.LABELS):
            run = self.root / label
            run.mkdir()
            config = {"dataset": "uf-p-2", "method": label, "seed": 42, "rounds": 1,
                      "max_reward_tokens": 256, "device": "cpu", "deterministic": True}
            write_json(run / "config.json", config)
            write_json(run / "status.json", {"state": "complete"})
            write_json(run / "provenance.json", {"training_metadata": "not an external test provenance"})
            write_json(run / "split.json", {"train_ids": ["train/1"], "validation_ids": ["train/2"],
                                            "released_test_rows": 2, "test_source_sha256": crossover.fingerprint(self.test_path)})
            (run / "seed-instruction.txt").write_text("Summarize preferences.")
            torch.manual_seed(42 + index)
            reward = RewardModel(str(base), device="cpu", max_length=256)
            reward.save(run / "reward-model")
            write_json(run / "metrics.json", {"rounds": [{"rm_train": {"parameter_sha256": reward.parameter_fingerprint()}}],
                                              "elapsed_seconds": 1})
            self.expected[label] = {}
            for summary_label, summary in (("fixed", "brief"), ("gepa", "verbose")):
                self.expected[label][summary_label] = [reward.score(summary, e.reward_pair.prompt,
                                                                  e.reward_pair.chosen, e.reward_pair.rejected)
                                                       for e in self.examples]
            source = [{"example_id": e.example_id, "summary": "brief" if label == "fixed" else "verbose",
                       "chosen_reward": scores[0], "rejected_reward": scores[1]}
                      for e, scores in zip(self.examples, self.expected[label][label])]
            write_json(run / "test-predictions.json", source)
        self.args = argparse.Namespace(
            fixed_run=self.root / "fixed", gepa_run=self.root / "gepa",
            fixed_predictions=self.root / "fixed/test-predictions.json",
            gepa_predictions=self.root / "gepa/test-predictions.json",
            output=self.root / "output", device="cpu", limit=0, threads=2)
        self.root_patch = patch.object(crossover, "ROOT", self.root)
        self.root_patch.start()
        self.addCleanup(self.root_patch.stop)

    def test_four_cells_replay_real_saved_checkpoints_without_generation_or_training(self):
        with patch("experiment.models.FrozenLM.__init__", side_effect=AssertionError("No generation")), \
                patch.object(RewardModel, "train_pairs", side_effect=AssertionError("No training")):
            result = crossover.run(self.args)
        self.assertTrue(result["complete"])
        self.assertTrue(result["diagonals_match_saved_rewards"])
        records = [json.loads(line) for line in (self.args.output / "predictions.jsonl").read_text().splitlines()]
        self.assertEqual(len(records), 8)
        for model in crossover.LABELS:
            for summary in crossover.LABELS:
                rows = [row for row in records if row["reward_model"] == model and row["summary_source"] == summary]
                self.assertEqual([row["example_id"] for row in rows], [e.example_id for e in self.examples])
                torch.testing.assert_close(torch.tensor([[row["chosen_reward"], row["rejected_reward"]] for row in rows]),
                                           torch.tensor(self.expected[model][summary]), rtol=0, atol=1e-6)
                self.assertEqual(result["matrix"][model][summary]["examples"], 2)
        saved = json.loads((self.args.output / "results.json").read_text())
        self.assertEqual(saved["summary_effect_gepa_minus_fixed"]["fixed"]["examples"], 2)
        self.assertEqual(json.loads((self.args.output / "status.json").read_text())["state"], "complete")

    def test_drift_is_reported_for_all_four_cells_on_a_replayed_subset(self):
        source = json.loads(self.args.fixed_predictions.read_text())
        source[0]["chosen_reward"] += 100
        write_json(self.args.fixed_predictions, source)
        self.args.limit = 1
        result = crossover.run(self.args)
        self.assertTrue(result["complete"])
        self.assertFalse(result["diagonals_match_saved_rewards"])
        self.assertEqual(result["diagonal_replay"]["fixed"]["reward_mismatches"], 1)
        self.assertEqual(result["selection"], "first N official test rows in release order")
        self.assertEqual(result["official_test_examples"], 2)
        self.assertTrue(all(result["matrix"][m][s]["examples"] == 1 for m in crossover.LABELS for s in crossover.LABELS))

    def test_reordered_predictions_are_rejected_before_model_loading(self):
        source = json.loads(self.args.gepa_predictions.read_text())
        write_json(self.args.gepa_predictions, list(reversed(source)))
        with patch("experiment.models.RewardModel", side_effect=AssertionError("Must fail before loading")):
            with self.assertRaisesRegex(ValueError, "complete official test split in order"):
                crossover.run(self.args)
        self.assertFalse(self.args.output.exists())

    def test_empty_summary_can_be_scored_under_plus_paper(self):
        source = json.loads(self.args.gepa_predictions.read_text())
        source[0]["summary"] = ""
        write_json(self.args.gepa_predictions, source)
        with self.assertRaisesRegex(ValueError, "Missing gepa summary"):
            crossover.load_inputs(self.args)
        for run in (self.args.fixed_run, self.args.gepa_run):
            path = run / "config.json"
            write_json(path, dict(json.loads(path.read_text()), protocol="plus-paper", selection_source="rollout"))
            split = run / "split.json"
            write_json(split, dict(json.loads(split.read_text()), selection_source="rollout"))
            metrics = run / "metrics.json"
            write_json(metrics, dict(json.loads(metrics.read_text()), selection_source="rollout"))
        _, _, predictions, _, _, _ = crossover.load_inputs(self.args)
        self.assertEqual(predictions["gepa"][0]["summary"], "")

    def test_test_data_or_reward_checkpoint_drift_is_rejected(self):
        original = self.test_path.read_text()
        self.test_path.write_text(original.replace("word10", "word11"))
        with self.assertRaisesRegex(ValueError, "Official test data changed"):
            crossover.load_inputs(self.args)
        self.test_path.write_text(original)
        metrics = self.args.fixed_run / "metrics.json"
        saved = json.loads(metrics.read_text())
        saved["rounds"][-1]["rm_train"]["parameter_sha256"] = "0" * 64
        write_json(metrics, saved)
        with self.assertRaisesRegex(ValueError, "checkpoint differs from training"):
            crossover.run(self.args)

    def test_mismatched_scheduler_or_target_is_rejected(self):
        path = self.args.gepa_run / "config.json"
        config = json.loads(path.read_text())
        write_json(path, dict(config, rm_scheduler="plus"))
        with self.assertRaisesRegex(ValueError, "rm_scheduler"):
            crossover.load_inputs(self.args)
        write_json(path, dict(config, reward_padding_side="tokenizer_default"))
        with self.assertRaisesRegex(ValueError, "reward_padding_side"):
            crossover.load_inputs(self.args)
        write_json(path, config)
        predictions = json.loads(self.args.gepa_predictions.read_text())
        predictions[0]["scored_pair"] = "eval"
        write_json(self.args.gepa_predictions, predictions)
        with self.assertRaisesRegex(ValueError, "evaluation target"):
            crossover.load_inputs(self.args)

    def test_different_training_split_is_rejected(self):
        split_path = self.args.gepa_run / "split.json"
        split = json.loads(split_path.read_text())
        split["train_ids"] = ["train/3"]
        write_json(split_path, split)
        with self.assertRaisesRegex(ValueError, "train_ids"):
            crossover.load_inputs(self.args)

    def test_missing_matching_evidence_does_not_establish_a_matched_comparison(self):
        for run in (self.args.fixed_run, self.args.gepa_run):
            (run / "seed-instruction.txt").write_text("")
        with self.assertRaisesRegex(ValueError, "Empty seed instruction"):
            crossover.load_inputs(self.args)
        for run in (self.args.fixed_run, self.args.gepa_run):
            (run / "seed-instruction.txt").write_text("Summarize preferences.")
            path = run / "split.json"
            split = json.loads(path.read_text())
            del split["validation_ids"]
            write_json(path, split)
        with self.assertRaisesRegex(ValueError, "Missing validation_ids"):
            crossover.load_inputs(self.args)

    def test_matching_prompt0_cannot_hide_different_summary_tasks(self):
        # Both fixtures use the same custom seed text, so the task wrapper is
        # the only difference and must be checked independently of prompt0.
        config_path = self.args.gepa_run / "config.json"
        config = json.loads(config_path.read_text())
        config["summary_task_version"] = "fixed-v1"
        write_json(config_path, config)
        with patch("experiment.models.RewardModel", side_effect=AssertionError("Must fail before loading")):
            with self.assertRaisesRegex(ValueError, "summary_task_version"):
                crossover.run(self.args)
        self.assertFalse(self.args.output.exists())

        # Missing versions in historical runs mean legacy, not the new default.
        config["summary_task_version"] = "legacy"
        write_json(config_path, config)
        crossover.load_inputs(self.args)

        for run in (self.args.fixed_run, self.args.gepa_run):
            config_path = run / "config.json"
            config = json.loads(config_path.read_text())
            config["summary_task_version"] = "fixed-v1"
            write_json(config_path, config)
        crossover.load_inputs(self.args)

    def test_external_predictions_require_matching_evaluation_provenance(self):
        external = self.root / "official-test/fixed/test-predictions.json"
        write_json(external, json.loads(self.args.fixed_predictions.read_text()))
        self.args.fixed_predictions = external
        provenance = external.with_name("provenance.json")
        write_json(provenance, {"run": str(self.args.fixed_run), "device": "cuda"})
        loaded = crossover.load_inputs(self.args)
        self.assertEqual(loaded[3], {"fixed": "cuda", "gepa": "cpu"})
        write_json(provenance, {"run": str(self.args.gepa_run), "device": "cuda"})
        with self.assertRaisesRegex(ValueError, "another run"):
            crossover.load_inputs(self.args)

    def test_paired_comparison_matches_ids_and_counts_wins_losses(self):
        first = [{"example_id": str(i), "accuracy": a, "margin": a, "nll": 1 - a}
                 for i, a in enumerate([1, 0, 1, 0])]
        second = [{"example_id": str(i), "accuracy": a, "margin": a, "nll": 1 - a}
                  for i, a in enumerate([0, 1, 1, 1])]
        comparison = crossover.paired(first, list(reversed(second)))
        self.assertEqual((comparison["wins"], comparison["losses"], comparison["ties"]), (2, 1, 1))
        self.assertEqual(comparison["accuracy_delta_pp"], 25)


if __name__ == "__main__":
    unittest.main()
