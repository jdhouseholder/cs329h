"""Persist real generation plumbing without model downloads or GPU work."""

from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import torch

from experiment.adapter import SummaryAdapter
from experiment.generations import generation_context, generation_log
from experiment.models import FrozenLM
from experiment.progress import monitor_run
from experiment.summary import SummaryOutputError


def frozen_lm(raw, output_ids=(8, 2)):
    lm = FrozenLM.__new__(FrozenLM)
    lm.device = torch.device("cpu")
    lm.max_input_tokens = 100
    lm.summary_max_new_tokens = 4
    lm.reflection_max_new_tokens = 4
    lm.tokenizer = Mock(eos_token_id=2, pad_token_id=0)
    lm.tokenizer.apply_chat_template.return_value = "rendered input"
    lm.tokenizer.return_value = {"input_ids": torch.tensor([[1, 3, 4]])}
    lm.tokenizer.decode.return_value = raw
    lm.model = SimpleNamespace(
        config=SimpleNamespace(max_position_embeddings=100),
        generation_config=SimpleNamespace(eos_token_id=2),
        generate=Mock(side_effect=lambda **kwargs: torch.cat(
            (kwargs["input_ids"], torch.tensor([output_ids])), dim=1)),
    )
    return lm


def example(identifier):
    return SimpleNamespace(
        example_id=identifier,
        history_messages=[{"role": "user", "content": "historical choices"}],
        reward_pair=SimpleNamespace(prompt="target", chosen="preferred", rejected="rejected"),
    )


def read_records(output):
    return [json.loads(line) for line in (output / "generations.jsonl").read_text().splitlines()]


class GenerationTests(unittest.TestCase):
    def test_empty_plus_outputs_reach_reward_scoring_and_logs_as_valid_text(self):
        for raw in ("", "##Summary\n"):
            with self.subTest(raw=raw), tempfile.TemporaryDirectory() as directory, redirect_stdout(io.StringIO()):
                lm = frozen_lm(raw)
                lm.summary_protocol, lm.summary_task_version = "plus", "fixed-v1"
                reward = SimpleNamespace(score=Mock(return_value=(1.0, 0.0)))
                adapter = SummaryAdapter(lm, reward)
                with generation_log(directory), generation_context(phase="evaluation"):
                    result = adapter.evaluate([example("empty")], {"summary_instructions": "policy"})
                reward.score.assert_called_once_with("", "target", "preferred", "rejected")
                self.assertEqual(result.outputs[0]["summary"], "")
                records = read_records(Path(directory))
                self.assertEqual([row["kind"] for row in records], ["summary", "summary_use", "evaluation"])
                self.assertTrue(records[0]["valid"])
                self.assertEqual(records[0]["summary_words"], 0)
                self.assertFalse(records[0]["compliance"]["under_word_limit"])

    def test_plus_compliance_reports_word_marker_and_token_limits_without_trimming(self):
        cases = [("##Summary\n" + " ".join(["word"] * 49), (8, 2), True, True, False),
                 ("##Summary\n" + " ".join(["word"] * 50), (8, 2), True, False, False),
                 ("Historical answer", (8, 8, 8, 8), False, True, True)]
        for raw, ids, marker, within_limit, capped in cases:
            with self.subTest(raw=raw), tempfile.TemporaryDirectory() as directory, redirect_stdout(io.StringIO()):
                lm = frozen_lm(raw, ids)
                lm.summary_protocol, lm.summary_task_version = "plus", "fixed-v1"
                with generation_log(directory):
                    summary = lm.summarize(example("x").history_messages, "Infer supported preferences.")
                record = read_records(Path(directory))[0]
                self.assertTrue(record["valid"])
                self.assertEqual(summary, raw.split("##Summary")[-1].strip())
                self.assertEqual(record["compliance"]["marker_present"], marker)
                self.assertEqual(record["compliance"]["under_50_words"], within_limit)
                self.assertEqual(record["compliance"]["output_capped"], capped)
                self.assertEqual(record["compliance"]["ended_with_eos"], not capped)

    def test_live_records_join_raw_normalized_cached_summaries_and_fresh_scores(self):
        raw = "Preamble\n##Summary\n" + " ".join(f"word{i}" for i in range(60))
        lm = frozen_lm(raw)
        reward = SimpleNamespace(score=Mock(side_effect=[(1.0, 0.0), (-1.0, 0.0)]))
        adapter = SummaryAdapter(lm, reward)
        with tempfile.TemporaryDirectory() as directory, redirect_stdout(io.StringIO()):
            output = Path(directory)
            with monitor_run(output):
                with generation_context(phase="search", round=2):
                    adapter.evaluate([example("first")], {"summary_instructions": "infer preferences"})
                    # Read before closing the writer: samples must be inspectable live.
                    first = read_records(output)
                    self.assertEqual([row["kind"] for row in first], ["summary", "summary_use", "evaluation"])
                with generation_context(phase="validation", round=2):
                    adapter.evaluate([example("second")], {"summary_instructions": "infer preferences"})
                records = read_records(output)
            self.assertEqual(lm.model.generate.call_count, 1)
            summary = records[0]
            self.assertEqual(summary["raw_output"], raw)
            self.assertEqual(len(summary["summary"].split()), 49)
            self.assertEqual(summary["normalization"]["trimmed_words"], 11)
            self.assertTrue(summary["valid"])
            self.assertEqual((summary["input_tokens"], summary["generated_tokens"]), (3, 2))
            self.assertTrue(summary["ended_with_eos"])
            self.assertEqual((summary["phase"], summary["round"], summary["example_id"]), ("search", 2, "first"))
            self.assertEqual(summary["instruction"], "infer preferences")
            self.assertEqual(len(summary["history_sha256"]), 64)
            self.assertEqual({row["summary_key"] for row in records}, {summary["summary_key"]})
            uses = [row for row in records if row["kind"] == "summary_use"]
            self.assertEqual([row["cached"] for row in uses], [False, True])
            self.assertEqual([row["example_id"] for row in uses], ["first", "second"])
            scores = [row for row in records if row["kind"] == "evaluation"]
            self.assertEqual([row["margin"] for row in scores], [1.0, -1.0])
            self.assertEqual(scores[-1]["phase"], "validation")
            self.assertNotIn("raw_output", (output / "status.json").read_text())

    def test_failed_summary_is_saved_and_context_does_not_leak_on_append(self):
        lm = frozen_lm("##Summary\n")
        adapter = SummaryAdapter(lm, None)
        with tempfile.TemporaryDirectory() as directory, redirect_stdout(io.StringIO()):
            output = Path(directory)
            with self.assertRaises(SummaryOutputError), monitor_run(output):
                with generation_context(phase="warmup"):
                    adapter.summarize_example(example("failed"), "policy")
            failed = read_records(output)[0]
            self.assertEqual(failed["raw_output"], "##Summary\n")
            self.assertFalse(failed["valid"])
            self.assertEqual(failed["error_type"], "SummaryOutputError")
            self.assertEqual(failed["example_id"], "failed")
            self.assertEqual(json.loads((output / "status.json").read_text())["state"], "failed")
            with generation_log(output):
                frozen_lm("##Summary Brief answers.").summarize(example("unused").history_messages, "policy")
            records = read_records(output)
            self.assertEqual(len(records), 2)
            self.assertTrue(records[-1]["valid"])
            self.assertIsNone(records[-1]["phase"])
            self.assertNotIn("example_id", records[-1])

    def test_reflections_keep_inputs_raw_text_final_policy_and_rejection_reason(self):
        cases = [
            ("Reasoning only", (8, 2), False, "malformed"),
            ("Incomplete reasoning", (8, 8, 8, 8), False, "output_capped"),
            ("Reasoning.\nFinal policy:\n```\nInfer supported preferences.\n```", (8, 2), True, None),
        ]
        with tempfile.TemporaryDirectory() as directory, redirect_stdout(io.StringIO()):
            output = Path(directory)
            with generation_log(output), generation_context(phase="search", round=0):
                for raw, ids, valid, reason in cases:
                    lm = frozen_lm(raw, ids)
                    policy = lm("instruction and feedback")
                    record = read_records(output)[-1]
                    self.assertEqual(record["raw_output"], raw)
                    self.assertEqual(record["kind"], "reflection")
                    self.assertEqual(record["input_messages"][-1]["content"], "instruction and feedback")
                    self.assertEqual(record["valid"], valid)
                    self.assertEqual(record["reason"], reason)
                    if valid:
                        self.assertEqual(record["final_policy"], policy)
                        self.assertNotIn("Reasoning", policy)
                    else:
                        self.assertEqual(policy, "```\n\n```")
                    if reason == "output_capped":
                        self.assertTrue(record["output_capped"])
                        self.assertFalse(record["ended_with_eos"])

    def test_execution_error_is_recorded_without_swallowing_it(self):
        lm = frozen_lm("unused")
        lm.model.generate.side_effect = RuntimeError("model execution failed")
        with tempfile.TemporaryDirectory() as directory, redirect_stdout(io.StringIO()):
            output = Path(directory)
            with generation_log(output), self.assertRaisesRegex(RuntimeError, "model execution failed"):
                lm("feedback")
            record = read_records(output)[0]
            self.assertFalse(record["valid"])
            self.assertEqual(record["error_type"], "RuntimeError")
            self.assertNotIn("raw_output", record)


if __name__ == "__main__":
    unittest.main()
