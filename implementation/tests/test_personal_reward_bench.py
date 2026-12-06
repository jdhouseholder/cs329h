"""Split isolation, complete targets, and frozen reward-checkpoint transfer."""

from contextlib import redirect_stdout
from copy import deepcopy
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from experiment import personal_reward_bench as bench
from experiment.data import Pair
from experiment.models import RewardModel, reward_messages
from test_models import write_tiny_model


def row(split, *, user="u1", conversation=None, question=None):
    return {"user_id": user, "conversation_id": conversation or f"{user}-{split}", "split": split,
            "context": [{"role": "user", "content": question or f"{split} question"}],
            "chosen": {"role": "model", "content": "chosen brief"},
            "rejected": {"role": "model", "content": "rejected verbose"}}


class BenchmarkDataTests(unittest.TestCase):
    def test_vllm_source_cannot_prepare_cpu_inference(self):
        source = ({"generation_backend": "vllm"}, "policy", "", [], {})
        with patch.object(bench, "source_run", return_value=source), \
                patch.object(bench, "load_release", side_effect=AssertionError("unexpected data access")):
            with self.assertRaisesRegex(ValueError, "requires CUDA"):
                bench.prepare(Path("source"), ["prism"], Path("output"), offline=True, device="cpu")

    def test_only_train_context_enters_summary_and_target_duplicates_survive(self):
        target = row("test", question="SECRET TARGET")
        rows = [target, row("val", question="SECRET VALIDATION"), row("train"), deepcopy(target)]
        users = bench.group_users(rows, "prism")
        history = bench.render_history(users["u1"]["train"], "prism", "history prefix\n")
        self.assertNotIn("SECRET", history[0]["content"])
        self.assertIn("train question", history[0]["content"])
        self.assertEqual(len(users["u1"]["test"]), 2)
        self.assertEqual([r["example_id"] for r in users["u1"]["test"]], ["prism/test/0", "prism/test/3"])
        changed = deepcopy(rows)
        changed[0]["chosen"]["content"] = "changed target answer"
        other = bench.group_users(changed, "prism")
        self.assertEqual(history, bench.render_history(other["u1"]["train"], "prism", "history prefix\n"))

    def test_multiturn_model_roles_and_literal_role_words_are_preserved(self):
        target = row("test")
        target["context"] = [{"role": "user", "content": "Print User: and Assistant: literally"},
                             {"role": "model", "content": "earlier answer"},
                             {"role": "user", "content": "follow-up"}]
        users = bench.group_users([row("train"), target], "prism")
        context = users["u1"]["test"][0]["context"]
        conditioned = bench.conditioned_messages("brief", context, "chosen")
        self.assertEqual([m["role"] for m in conditioned], ["user", "assistant", "user", "assistant"])
        self.assertIn("Print User: and Assistant: literally", conditioned[0]["content"])
        self.assertEqual(conditioned[1:3], context[1:])

    def test_rejects_conversation_crossing_context_target_and_target_in_history(self):
        with self.assertRaisesRegex(ValueError, "Conversation crosses"):
            bench.group_users([row("train", conversation="same"), row("test", conversation="same")], "prism")
        with self.assertRaisesRegex(ValueError, "own summary history"):
            bench.group_users([row("train", question="same"), row("test", question="same")], "prism")
        with self.assertRaisesRegex(ValueError, "Missing training context"):
            bench.group_users([row("test")], "prism")

    def test_overlap_detects_reversed_target_pairs_in_source_history(self):
        users = bench.group_users([row("train"), row("test")], "prism")
        target = users["u1"]["test"][0]
        pair = Pair("test question", target["rejected"], target["chosen"])
        other = Pair("another question", "one", "two")
        example = SimpleNamespace(user_id=None, history_pairs=[pair], reward_pair=other, train_pair=other)
        report = bench.overlap_report(users, [example])
        self.assertEqual(report["target_pairs_in_source_training_pool"], [target["example_id"]])

    def test_metrics_use_pairs_and_count_ties_as_incorrect(self):
        rows = [bench.group_users([row("train"), row("test", user="u1")], "prism")["u1"]["test"][0]] * 3
        predictions = [bench.prediction("brief", r, scores) for r, scores in zip(rows, [(2., 1.), (0., 0.), (1., 2.)])]
        report = bench.report_predictions(predictions, 42)
        self.assertEqual(report["pairs"], 3)
        self.assertEqual(report["correct"], 1)
        self.assertEqual(report["accuracy"], 1 / 3)
        self.assertEqual(report["ties"], 1)


class BenchmarkModelTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.run = self.root / "run"
        self.run.mkdir()
        write_tiny_model(self.root / "base")
        with redirect_stdout(io.StringIO()):
            self.reward = RewardModel(str(self.root / "base"), device="cpu", max_length=256)
            self.reward.save(self.run / "reward-model")
            self.fingerprint = self.reward.parameter_fingerprint()

    def test_structured_scoring_matches_plus_and_keeps_model_unchanged(self):
        context = [{"role": "user", "content": "first question"},
                   {"role": "assistant", "content": "earlier answer"},
                   {"role": "user", "content": "next question"}]
        target = {"example_id": "test", "context": context, "chosen": "chosen brief", "rejected": "rejected verbose"}
        self.assertEqual(bench.conditioned_messages("brief", context, "chosen brief"),
                         reward_messages("brief", bench.prompt_text(context), "chosen brief"))
        actual = bench.score_target(self.reward, "brief", target)
        expected = self.reward.score("brief", bench.prompt_text(context), target["chosen"], target["rejected"])
        torch.testing.assert_close(torch.tensor(actual), torch.tensor(expected))
        self.assertEqual(self.reward.parameter_fingerprint(), self.fingerprint)
        self.reward.max_length = 1
        with self.assertRaisesRegex(ValueError, "no target was truncated"):
            bench.score_target(self.reward, "brief", target)

    def test_cpu_length_check_expands_allowance_without_truncating_history(self):
        users = bench.group_users([row("train"), row("test")], "prism")
        histories = {"prism": {"u1": bench.render_history(users["u1"]["train"], "uf-p-2", "")}}
        original = deepcopy(histories)
        config = {"summarizer": str(self.root / "base"), "summary_tokens": 4,
                  "max_input_tokens": 8, "max_reward_tokens": 256, "summary_task_version": "fixed-v1"}
        effective, report = bench.check_lengths(config, "fixed prompt", {"prism": users}, histories, self.run)
        self.assertGreater(effective["max_input_tokens"], 8)
        self.assertEqual(config["max_input_tokens"], 8)
        self.assertEqual(histories, original)
        self.assertEqual(report["histories_over_model_context"], [])
        self.assertFalse(report["history_truncation"])
        too_long = {"prism": {"u1": [{"role": "user", "content": "word10 " * 300}]}}
        _, report = bench.check_lengths(config, "fixed prompt", {"prism": users}, too_long, self.run)
        self.assertEqual(report["histories_over_model_context"], ["prism/u1"])

    def test_end_to_end_uses_final_checkpoint_without_training_or_repeat_generation(self):
        users = bench.group_users([row("train"), row("val"), row("test")], "prism")
        histories = {"prism": {"u1": bench.render_history(users["u1"]["train"], "uf-p-2", "")}}
        output = self.root / "evaluation"
        output.mkdir()
        plan = {"source": {"run": str(self.run), "reward_parameter_sha256": self.fingerprint},
                "device": "cpu", "overlap": {"prism": {"target_pairs_in_source_training_pool": []}},
                "releases": {"prism": {"inner_rows": {"test": 1}}}}
        config = {"device": "cpu", "max_reward_tokens": 256, "seed": 42}
        generated = []

        class Summarizer:
            def __init__(self, *args):
                pass

            def summarize_batch(self, history, instruction, *, contexts):
                generated.extend(history)
                return ["brief"] * len(history)

            def close(self):
                pass

        with redirect_stdout(io.StringIO()), \
                patch("experiment.test_scores.CachedSummarizer", Summarizer), \
                patch("experiment.test_scores.generation_runtime_identity", return_value={"test": "fixed"}), \
                patch.object(RewardModel, "train_pairs", side_effect=AssertionError("Must not train")):
            first = bench.evaluate(plan, config, "fixed prompt", {"prism": users}, histories, output)
            repeated = bench.evaluate(plan, config, "fixed prompt", {"prism": users}, histories, output)
        self.assertEqual(first, repeated)
        self.assertEqual(len(generated), 1)
        self.assertFalse(first["training"])
        self.assertFalse(first["prompt_search"])
        self.assertEqual(first["datasets"]["prism"]["pairs"], 1)
        self.assertTrue((output / "prism-predictions.json").is_file())
        altered = deepcopy(plan)
        altered["device"] = "cuda"
        with patch("experiment.test_scores.generation_runtime_identity", return_value={"test": "fixed"}):
            with self.assertRaisesRegex(ValueError, "Runtime changed"):
                bench.evaluate(altered, config, "fixed prompt", {"prism": users}, histories, output)
        with patch("experiment.test_scores.generation_runtime_identity", return_value={"test": "fixed"}):
            saved = output / "results.json"
            forged = json.loads(saved.read_text())
            forged["datasets"]["prism"]["correct"] += 1
            saved.write_text(json.dumps(forged))
            with self.assertRaisesRegex(ValueError, "metrics differ"):
                bench.evaluate(plan, config, "fixed prompt", {"prism": users}, histories, output)
            (output / "provenance.json").unlink()
            with self.assertRaisesRegex(ValueError, "missing their original provenance"):
                bench.evaluate(plan, config, "fixed prompt", {"prism": users}, histories, output)


if __name__ == "__main__":
    unittest.main()
