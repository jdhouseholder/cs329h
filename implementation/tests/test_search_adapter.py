"""Search recovers from generated empty summaries; runtime failures remain fatal."""

import tempfile
import math
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from gepa import EvaluationBatch, optimize

from experiment.adapter import SUMMARY_REFLECTION_TEMPLATE, SummaryAdapter
from experiment.run import SearchLogger, search_summary
from experiment.search_adapter import SearchAdapter
from experiment.summary import SummaryOutputError


def example(identifier):
    return SimpleNamespace(
        example_id=identifier,
        history_messages=({"role": "user", "content": identifier},),
        reward_pair=SimpleNamespace(prompt=identifier, chosen="chosen", rejected="rejected"),
    )


def candidate(instruction):
    return {"summary_instructions": instruction}


class Summarizer:
    def __init__(self):
        self.calls = []

    def summarize(self, history, instruction):
        identifier = history[0]["content"]
        self.calls.append((identifier, instruction))
        if instruction == "broken" and identifier == "invalid-row":
            raise SummaryOutputError("empty summary after ##Summary")
        return instruction


class Reward:
    def __init__(self):
        self.calls = []

    def score(self, summary, prompt, chosen, rejected):
        assert isinstance(summary, str) and summary.strip()
        self.calls.append((summary, prompt))
        return ({"initial": 0.0, "broken": 2.0, "better": 1.0}[summary], 0.0)


class SearchAdapterTest(unittest.TestCase):
    def setUp(self):
        self.summarizer, self.reward = Summarizer(), Reward()
        self.base = SummaryAdapter(self.summarizer, self.reward)
        self.adapter = SearchAdapter(self.base, "initial")

    def test_rollout_boundary_rejects_test_and_other_rounds_before_any_model_call(self):
        adapter = SearchAdapter(self.base, "initial", allowed_example_ids=["current-row"])
        for forbidden in ("official-test-row", "next-round-row"):
            with self.subTest(forbidden=forbidden), self.assertRaisesRegex(ValueError, "current training rollout"):
                adapter.evaluate([example("current-row"), example(forbidden)], candidate("initial"),
                                 capture_traces=True)
        self.assertEqual(self.summarizer.calls, [])
        self.assertEqual(self.reward.calls, [])
        self.assertEqual(adapter.rejected_instructions, {})

    def test_rollout_boundary_requires_reward_pairs_even_if_target_routing_changes(self):
        self.base.eval_pair_ids = frozenset(["current-row"])
        with self.assertRaisesRegex(ValueError, "requires the current rollout's reward pairs"):
            SearchAdapter(self.base, "initial", allowed_example_ids=["current-row"])
        self.base.eval_pair_ids = frozenset(["official-test-row"])
        adapter = SearchAdapter(self.base, "initial", allowed_example_ids=["current-row"])
        row = example("current-row")
        row.eval_pair = SimpleNamespace(prompt="wrong eval target", chosen="eval chosen", rejected="eval rejected")
        result = adapter.evaluate([row], candidate("initial"), capture_traces=True)
        self.assertEqual(result.outputs[0]["scored_pair"], "reward")
        self.assertEqual(self.reward.calls, [("initial", "current-row")])
        feedback = adapter.make_reflective_dataset(candidate("initial"), result, ["summary_instructions"])
        self.assertEqual(feedback["summary_instructions"][0]["Feedback"]["target_prompt"], "current-row")

    def test_rollout_boundary_rejects_foreign_or_eval_feedback_before_reflection(self):
        adapter = SearchAdapter(self.base, "initial", allowed_example_ids=["current-row"])
        for output, message in (({"example_id": "official-test-row", "scored_pair": "reward"},
                                 "current training rollout"),
                                ({"example_id": "current-row", "scored_pair": "eval"},
                                 "reward-pair feedback")):
            batch = EvaluationBatch(outputs=[output], scores=[0.0], trajectories=[{"output": output}])
            with self.subTest(output=output), patch.object(self.base, "make_reflective_dataset") as reflect:
                with self.assertRaisesRegex(ValueError, message):
                    adapter.make_reflective_dataset(candidate("initial"), batch, ["summary_instructions"])
                reflect.assert_not_called()

    def test_partial_success_is_discarded_and_failure_has_complete_traces(self):
        rows = [example("good-row"), example("invalid-row"), example("unattempted-row")]
        with patch("experiment.search_adapter.event") as log:
            result = self.adapter.evaluate(rows, candidate("broken"), capture_traces=True)
        self.assertEqual(result.scores, [self.base.invalid_score] * 3)
        self.assertEqual(self.reward.calls, [("broken", "good-row")])
        self.assertEqual(len(result.trajectories), len(rows))
        for output in result.outputs:
            self.assertTrue(output["invalid"])
            self.assertTrue(output["selection_penalty"])
            self.assertEqual(output["failed_example_id"], "invalid-row")
            for field in ("summary", "chosen_reward", "rejected_reward", "margin"):
                self.assertIsNone(output[field])
        self.assertEqual(log.call_args.args[0], "gepa.summary_rejection")
        self.assertEqual(log.call_args.kwargs["rejected_instructions"], 1)
        feedback = self.adapter.make_reflective_dataset(
            candidate("broken"), result, ["summary_instructions"])
        self.assertEqual(len(feedback["summary_instructions"]), 3)

    def test_repeated_rejection_does_not_regenerate_or_score(self):
        self.adapter.evaluate([example("invalid-row")], candidate("broken"))
        before = (list(self.summarizer.calls), list(self.reward.calls))
        result = self.adapter.evaluate([example("other-row")], candidate("broken"))
        self.assertEqual(result.scores, [self.base.invalid_score])
        self.assertIsNone(result.trajectories)
        self.assertEqual((self.summarizer.calls, self.reward.calls), before)
        self.assertEqual(set(self.adapter.rejected_instructions), {"broken"})

    def test_rejected_eval_candidate_keeps_eval_target_in_trace(self):
        row = example("invalid-row")
        row.eval_pair = SimpleNamespace(prompt="eval query", chosen="eval chosen", rejected="eval rejected")
        base = SummaryAdapter(self.summarizer, self.reward, eval_pair_ids=[row.example_id])
        adapter = SearchAdapter(base, "initial")
        result = adapter.evaluate([row], candidate("broken"), capture_traces=True)
        self.assertEqual(result.outputs[0]["scored_pair"], "eval")
        self.assertEqual(result.trajectories[0]["target_prompt"], "eval query")
        self.assertEqual(result.trajectories[0]["chosen_response"], "eval chosen")

    def test_external_rejection_is_logged_once_and_preserves_original_reason(self):
        failure = SummaryOutputError("empty during training summary preparation")
        with patch("experiment.search_adapter.event") as log:
            self.adapter.reject_instruction("broken", failure)
            self.adapter.reject_instruction("broken", SummaryOutputError("later failure"))
            result = self.adapter.evaluate([example("other-row")], candidate("broken"))
        self.assertEqual(log.call_count, 1)
        self.assertEqual(result.outputs[0]["error"], str(failure))
        self.assertEqual(self.summarizer.calls, [])

    def test_seed_and_execution_failures_propagate(self):
        for error, instruction in (
            (SummaryOutputError("empty seed"), "initial"),
            (RuntimeError("CUDA execution failed"), "broken"),
            (ValueError("Generation input exceeds context"), "broken"),
        ):
            with self.subTest(error=error), patch.object(self.summarizer, "summarize", side_effect=error):
                with self.assertRaises(type(error)) as caught:
                    self.adapter.evaluate([example("row")], candidate(instruction))
                self.assertIs(caught.exception, error)
        with patch.object(self.reward, "score", return_value=(float("nan"), 0.0)):
            with self.assertRaisesRegex(ValueError, "Nonfinite reward"):
                self.adapter.evaluate([example("row")], candidate("broken"))
        self.assertEqual(self.adapter.rejected_instructions, {})

    def test_initial_rollout_draw_is_consumed_once_in_order_before_fresh_screens(self):
        rows = [example("row 1"), example("row 2")]
        adapter = SearchAdapter(self.base, "initial", allowed_example_ids=["row 1", "row 2"],
                                incoming_rollout=(rows, ["better", "broken"]))
        for batch, policy in ((list(reversed(rows)), "initial"), (rows, "better"), (rows[:1], "initial")):
            with self.assertRaisesRegex(ValueError, "full rollout"):
                adapter.evaluate(batch, candidate(policy))
        first = adapter.evaluate(rows, candidate("initial"))
        self.assertEqual([row["summary"] for row in first.outputs], ["better", "broken"])
        self.assertEqual(self.summarizer.calls, [])
        screen = adapter.evaluate(rows[:1], candidate("initial"))
        self.assertEqual(screen.outputs[0]["summary"], "initial")
        self.assertEqual(self.summarizer.calls, [("row 1", "initial")])

    def test_real_gepa_scores_feedback_overlap_without_a_content_penalty(self):
        copied = "Remain calm, speak softly, and slowly back away from bears while keeping an eye on them."
        row = example("train")
        row.reward_pair.chosen = copied
        self.reward.score = lambda summary, *args: ((1.0, 0.0) if summary == copied else (0.0, 0.0))
        with tempfile.TemporaryDirectory() as directory:
            from pathlib import Path

            logger = SearchLogger(Path(directory) / "gepa.log")
            with patch("experiment.search_adapter.event") as log:
                result = optimize(
                    seed_candidate=candidate("initial"), trainset=[row],
                    valset=[example("validation")], adapter=self.adapter,
                    reflection_lm=lambda prompt: f"```\n{copied}\n```",
                    reflection_prompt_template=SUMMARY_REFLECTION_TEMPLATE,
                    reflection_minibatch_size=1, max_metric_calls=4,
                    run_dir=directory, write_agent_state=True, seed=42,
                    raise_on_exception=True, logger=logger,
                )
            logger.raise_for_errors()
        self.assertEqual(result.best_candidate, candidate(copied))
        log.assert_not_called()
        self.assertFalse(self.adapter.rejected_instructions)
        self.assertTrue(any(instruction == copied for _, instruction in self.summarizer.calls))
        measured = self.adapter.evaluate([row], candidate(copied), capture_traces=True)
        self.assertGreater(measured.scores[0], math.log(.5))
        self.assertNotIn("selection_penalty", measured.outputs[0])
        summary = search_summary(result, logger, "initial", rejected_instructions=self.adapter.rejected_instructions)
        self.assertEqual(summary["instruction_rejected_candidates"], 0)
        self.assertEqual(summary["summary_rejected_candidates"], 0)
        self.assertEqual(self.base.evaluate([row], candidate(copied)).scores, measured.scores)

    def test_base_adapter_remains_strict_and_later_failure_is_tracked(self):
        initial = self.adapter.evaluate([example("good-row")], candidate("broken"))
        self.assertGreater(initial.scores[0], math.log(.5))
        self.adapter.evaluate([example("invalid-row")], candidate("broken"))
        self.assertIn("broken", self.adapter.rejected_instructions)
        with self.assertRaises(SummaryOutputError):
            self.base.evaluate([example("invalid-row")], candidate("broken"))

    def test_real_gepa_survives_full_validation_failure_then_selects_good_candidate(self):
        proposals = iter(("```\nbroken\n```", "```\nbetter\n```"))
        with tempfile.TemporaryDirectory() as directory:
            result = optimize(
                seed_candidate=candidate("initial"), trainset=[example("train")],
                valset=[example("good-row"), example("invalid-row")],
                adapter=self.adapter, reflection_lm=lambda prompt: next(proposals),
                reflection_prompt_template=SUMMARY_REFLECTION_TEMPLATE,
                reflection_minibatch_size=1, max_metric_calls=10,
                run_dir=directory, write_agent_state=True, seed=42,
                raise_on_exception=True,
            )
        self.assertEqual(result.best_candidate, candidate("better"))
        broken_index = result.candidates.index(candidate("broken"))
        self.assertEqual(result.val_aggregate_scores[broken_index], self.base.invalid_score)
        self.assertEqual(set(result.val_subscores[broken_index].values()), {self.base.invalid_score})
        self.assertTrue(all(broken_index not in front
                            for front in result.per_val_instance_best_candidates.values()))
        self.assertEqual(result.total_metric_calls, 10)
        self.assertIn(("broken", "train"), self.reward.calls)
        self.assertNotIn(("broken", "invalid-row"), self.reward.calls)


if __name__ == "__main__":
    unittest.main()
