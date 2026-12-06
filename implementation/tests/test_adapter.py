"""Check the prompt/reward boundary without downloads, CUDA, or LLM calls."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from gepa import optimize

from experiment.adapter import SUMMARY_REFLECTION_TEMPLATE, SummaryAdapter
from experiment.generations import generation_context
from experiment.models import FrozenLM, ReflectionOutputError
from experiment.run import SearchLogger


def example(history="earlier preferences", identifier="row"):
    return SimpleNamespace(
        example_id=identifier,
        history_messages=({"role": "user", "content": history},),
        reward_pair=SimpleNamespace(prompt="target query", chosen="private chosen", rejected="private rejected"),
    )


class Summarizer:
    def __init__(self):
        self.calls = []

    def summarize(self, messages, instruction):
        self.calls.append((messages, instruction))
        return instruction


class Reward:
    def __init__(self):
        self.calls = []
        self.values = (-1.0, 1.0)

    def score(self, summary, prompt, chosen, rejected):
        self.calls.append((summary, prompt, chosen, rejected))
        return (1.0, -1.0) if summary == "better" else self.values


class AdapterTest(unittest.TestCase):
    def setUp(self):
        self.summarizer, self.reward = Summarizer(), Reward()
        self.adapter = SummaryAdapter(self.summarizer, self.reward)
        self.candidate = {"summary_instructions": "initial"}

    def test_target_isolation_and_reflective_feedback(self):
        batch = self.adapter.evaluate([example()], self.candidate, capture_traces=True)
        self.assertEqual(self.summarizer.calls, [([{"role": "user", "content": "earlier preferences"}], "initial")])
        self.assertEqual(self.reward.calls, [("initial", "target query", "private chosen", "private rejected")])
        feedback = self.adapter.make_reflective_dataset(self.candidate, batch, ["summary_instructions"])
        record = feedback["summary_instructions"][0]
        self.assertEqual(record["Feedback"]["preferred_response"], "private chosen")
        self.assertFalse(record["Feedback"]["correct"])
        self.assertNotIn("target_prompt", record["Inputs"])

    def test_cache_uses_history_and_instruction_but_not_reward_scores(self):
        self.adapter.evaluate([example()], self.candidate)
        self.reward.values = (3.0, 0.0)
        refreshed = self.adapter.evaluate([example(identifier="different id")], self.candidate)
        self.assertEqual(len(self.summarizer.calls), 1)
        self.assertEqual(len(self.reward.calls), 2)
        self.assertEqual(refreshed.outputs[0]["margin"], 3.0)
        self.adapter.evaluate([example(history="different history")], self.candidate)
        self.adapter.evaluate([example()], {"summary_instructions": "different instruction"})
        self.assertEqual(len(self.summarizer.calls), 3)

    def test_fresh_generation_preserves_duplicate_occurrences_within_and_across_phases(self):
        rows = [example(identifier="a"), example(identifier="b")]
        for batched in (False, True):
            with self.subTest(batched=batched):
                draws = iter(["first", "second", "third", "fourth"])
                lm = SimpleNamespace(summarize=lambda *_: next(draws))
                if batched:
                    lm.summary_batch_size = 2
                    lm.summarize_batch = lambda histories, instruction, *, contexts: [next(draws) for _ in histories]
                adapter = SummaryAdapter(lm, self.reward, memoize_summaries=False)
                for phase, expected in (("search", ["first", "second"]), ("evaluation", ["third", "fourth"])):
                    with generation_context(phase=phase):
                        result = adapter.evaluate(rows, self.candidate)
                    self.assertEqual([row["summary"] for row in result.outputs], expected)
                with self.assertRaisesRegex(ValueError, "cannot import"):
                    SummaryAdapter(lm, self.reward, memoize_summaries=False, summary_cache={"old": "draw"})

    def test_official_eval_targets_do_not_replace_training_feedback_or_enter_summaries(self):
        train, test = example(identifier="train"), example(identifier="test")
        test.eval_pair = SimpleNamespace(prompt="eval query", chosen="eval preferred", rejected="eval rejected")
        adapter = SummaryAdapter(self.summarizer, self.reward, eval_pair_ids=[test.example_id])
        batch = adapter.evaluate([train, test], self.candidate, capture_traces=True)
        self.assertEqual(self.reward.calls, [
            ("initial", "target query", "private chosen", "private rejected"),
            ("initial", "eval query", "eval preferred", "eval rejected"),
        ])
        self.assertEqual([row["scored_pair"] for row in batch.outputs], ["reward", "eval"])
        self.assertEqual(batch.trajectories[1]["chosen_response"], "eval preferred")
        self.assertEqual(len(self.summarizer.calls), 1)
        self.assertNotIn("eval query", str(self.summarizer.calls))
        legacy = SummaryAdapter(self.summarizer, self.reward)
        legacy.evaluate([test], self.candidate)
        self.assertEqual(self.reward.calls[-1][1], "target query")

    def test_no_summary_baseline_skips_summarizer(self):
        adapter = SummaryAdapter(self.summarizer, self.reward, use_summary=False)
        batch = adapter.evaluate([example()], self.candidate)
        self.assertEqual(self.summarizer.calls, [])
        self.assertIsNone(self.reward.calls[0][0])
        self.assertEqual(batch.outputs[0]["summary"], "")

    def test_empty_plus_summaries_are_scored_and_cached_in_both_generation_paths(self):
        from unittest.mock import Mock

        for batched in (False, True):
            with self.subTest(batched=batched):
                lm = SimpleNamespace(summary_protocol="plus", summarize=Mock(return_value=""))
                if batched:
                    lm.summary_batch_size = 2
                    lm.summarize_batch = Mock(return_value=[""])
                reward = Reward()
                adapter = SummaryAdapter(lm, reward)
                first = adapter.evaluate([example()], self.candidate, capture_traces=True)
                adapter.evaluate([example()], self.candidate)
                self.assertEqual([call[0] for call in reward.calls], ["", ""])
                self.assertEqual(first.outputs[0]["summary"], "")
                self.assertEqual(first.trajectories[0]["output"]["summary"], "")
                self.assertGreater(first.scores[0], adapter.invalid_score)
                (lm.summarize_batch if batched else lm.summarize).assert_called_once()

    def test_ties_extreme_margins_and_no_traces(self):
        for rewards, probability, accuracy in [((0, 0), 0.5, 0.0), ((1000, 0), 1.0, 1.0), ((-1000, 0), 0.0, 0.0)]:
            self.reward.values = rewards
            batch = self.adapter.evaluate([example()], self.candidate)
            self.assertEqual(batch.outputs[0]["probability"], probability)
            self.assertEqual(batch.outputs[0]["accuracy"], accuracy)
            self.assertIsNone(batch.trajectories)

    def test_nonfinite_invalid_and_infrastructure_errors_fail_explicitly(self):
        for value in (float("nan"), float("inf"), float("-inf")):
            self.reward.values = (value, 0.0)
            with self.assertRaisesRegex(ValueError, "Nonfinite reward"):
                self.adapter.evaluate([example()], self.candidate)
        with self.assertRaises(ValueError):
            self.adapter.evaluate([example()], {"summary_instructions": " "})
        self.summarizer.summarize = lambda *args: ""
        with self.assertRaisesRegex(ValueError, "Empty or invalid summary"):
            self.adapter.evaluate([example(history="not cached")], self.candidate)
        def unavailable(*args):
            raise RuntimeError("model unavailable")
        self.reward.score = unavailable
        with self.assertRaisesRegex(RuntimeError, "model unavailable"):
            self.adapter.evaluate([example()], self.candidate)

    def test_saved_reflection_system_is_used_in_generation(self):
        lm = FrozenLM.__new__(FrozenLM)
        lm.reflection_system = "Use the original saved reflection instructions."
        lm.reflection_max_new_tokens = 2048
        with patch.object(lm, "_generate", return_value="Final policy:\n```\nCompare choices.\n```") as generate:
            self.assertEqual(lm("Feedback"), "```\nCompare choices.\n```")
        self.assertEqual(generate.call_args.args[0][0],
                         {"role": "system", "content": lm.reflection_system})

    def test_real_gepa_search_accepts_improved_candidate(self):
        reflection_prompts = []
        def reflect(prompt):
            reflection_prompts.append(prompt)
            return "```\nbetter\n```"
        train, validation = example(identifier="train"), example(identifier="validation")
        train.reward_pair.prompt = "TRAIN target"
        validation.reward_pair.prompt = "VALIDATION target"
        with tempfile.TemporaryDirectory() as directory:
            result = optimize(
                seed_candidate=self.candidate, trainset=[train], valset=[validation], adapter=self.adapter,
                reflection_lm=reflect, reflection_minibatch_size=1,
                reflection_prompt_template=SUMMARY_REFLECTION_TEMPLATE,
                max_metric_calls=4, run_dir=directory, seed=42,
            )
        self.assertEqual(result.best_candidate, {"summary_instructions": "better"})
        self.assertEqual(len(reflection_prompts), 1)
        self.assertIn("TRAIN target", reflection_prompts[0])
        self.assertNotIn("VALIDATION target", reflection_prompts[0])
        self.assertIn("application appends the fixed summary task", reflection_prompts[0])
        self.assertIn("Reason step by step", reflection_prompts[0])

    def test_shared_feedback_phrases_do_not_veto_a_candidate(self):
        row = example()
        row.reward_pair.chosen = "A hockey goalie blocking a Vaughn item can also block another item."
        batch = self.adapter.evaluate([row], self.candidate, capture_traces=True)
        self.adapter.make_reflective_dataset(self.candidate, batch, ["summary_instructions"])
        calls = len(self.summarizer.calls)
        copied = "Be concise. A HOCKEY goalie, blocking a Vaughn item\ncan also block another item!"
        result = self.adapter.evaluate([row], {"summary_instructions": copied})
        self.assertEqual(len(self.summarizer.calls), calls + 1)
        self.assertEqual(result.outputs[0]["summary"], copied)

    def test_real_gepa_reflects_on_two_training_rows_without_validation_targets(self):
        prompts = []
        train = [example(history=f"history {index}", identifier=f"train-{index}") for index in range(2)]
        for index, row in enumerate(train):
            row.reward_pair.prompt = f"TRAIN TARGET {index}"
        validation = example(identifier="validation")
        validation.reward_pair.prompt = "VALIDATION TARGET"

        def reflect(prompt):
            prompts.append(prompt)
            return "```\nbetter\n```"

        with tempfile.TemporaryDirectory() as directory, patch("experiment.adapter.event") as log:
            result = optimize(
                seed_candidate=self.candidate, trainset=train, valset=[validation], adapter=self.adapter,
                reflection_lm=reflect, reflection_minibatch_size=2,
                reflection_prompt_template=SUMMARY_REFLECTION_TEMPLATE,
                max_metric_calls=6, run_dir=directory, seed=42, raise_on_exception=True,
            )
        self.assertEqual(result.best_candidate, {"summary_instructions": "better"})
        self.assertEqual(result.total_metric_calls, 6)  # 1 seed + 2 parent + 2 child + 1 validation.
        self.assertEqual(len(prompts), 1)
        for index in range(2):
            self.assertIn(f"TRAIN TARGET {index}", prompts[0])
            self.assertIn(f"history {index}", prompts[0])
        self.assertNotIn("VALIDATION TARGET", prompts[0])
        feedback = [call.kwargs for call in log.call_args_list if call.args[0] == "reflection.feedback"]
        self.assertEqual(len(feedback), 1)
        self.assertEqual(feedback[0]["examples"], 2)
        self.assertEqual(set(feedback[0]["example_ids"]), {"train-0", "train-1"})

    def test_real_gepa_scratch_reasoning_never_reaches_the_summarizer(self):
        reflector = FrozenLM.__new__(FrozenLM)
        reflector.reflection_max_new_tokens = 2048
        train, validation = example(identifier="train"), example(identifier="validation")
        train.reward_pair.chosen = "The violet mechanical elephant carefully crossed the narrow bridge at midnight."
        raw = f"Scratchpad: The feedback mentions {train.reward_pair.chosen}\nFinal policy:\n```\nbetter\n```"
        with tempfile.TemporaryDirectory() as directory, patch.object(reflector, "_generate", return_value=raw):
            result = optimize(
                seed_candidate=self.candidate, trainset=[train], valset=[validation], adapter=self.adapter,
                reflection_lm=reflector, reflection_prompt_template=SUMMARY_REFLECTION_TEMPLATE,
                reflection_minibatch_size=1, max_metric_calls=4, run_dir=directory, seed=42,
                raise_on_exception=True,
            )
        self.assertEqual(result.best_candidate, {"summary_instructions": "better"})
        self.assertEqual({instruction for _, instruction in self.summarizer.calls}, {"initial", "better"})

    def test_real_gepa_skips_malformed_scratch_outputs_then_accepts_final_policy(self):
        reflector = FrozenLM.__new__(FrozenLM)
        reflector.reflection_max_new_tokens = 2048
        outputs = [
            "Scratchpad: More evidence is needed before proposing a policy.",
            "Scratchpad: Compare alternatives.\nFinal policy:\n```\nunfinished policy",
            "Scratchpad: No useful revision.\nFinal policy:\n```\n\n```",
            "Scratchpad: Extract supported preferences.\nFinal policy:\n```\nbetter\n```",
        ]
        with tempfile.TemporaryDirectory() as directory, \
                patch.object(reflector, "_generate", side_effect=outputs) as generate:
            logger = SearchLogger(Path(directory) / "gepa.log")
            result = optimize(
                seed_candidate=self.candidate, trainset=[example(identifier="train")],
                valset=[example(identifier="validation")], adapter=self.adapter,
                reflection_lm=reflector, reflection_prompt_template=SUMMARY_REFLECTION_TEMPLATE,
                reflection_minibatch_size=1, max_metric_calls=7, logger=logger, seed=42,
                raise_on_exception=True,
            )
            logger.raise_for_errors()
        self.assertEqual(generate.call_count, 4)
        self.assertEqual(logger.invalid_proposals, 3)
        self.assertEqual(logger.valid_proposals, 1)
        self.assertEqual(result.best_candidate, {"summary_instructions": "better"})
        self.assertEqual({instruction for _, instruction in self.summarizer.calls}, {"initial", "better"})

    def test_real_gepa_accepts_unfenced_final_policy_without_copying_reasoning(self):
        reflector = FrozenLM.__new__(FrozenLM)
        reflector.reflection_max_new_tokens = 2048
        train = example(identifier="train")
        train.reward_pair.chosen = "The violet mechanical elephant carefully crossed the narrow bridge at midnight."
        outputs = [
            "Reasoning: There is no usable revision.\nFinal policy:\n",
            f"Reasoning: The feedback mentions {train.reward_pair.chosen}\n\nFinal policy:  \nbetter",
        ]
        with tempfile.TemporaryDirectory() as directory, \
                patch.object(reflector, "_generate", side_effect=outputs) as generate:
            logger = SearchLogger(Path(directory) / "gepa.log")
            result = optimize(
                seed_candidate=self.candidate, trainset=[train],
                valset=[example(identifier="validation")], adapter=self.adapter,
                reflection_lm=reflector, reflection_prompt_template=SUMMARY_REFLECTION_TEMPLATE,
                reflection_minibatch_size=1, max_metric_calls=5, logger=logger, seed=42,
                raise_on_exception=True,
            )
            logger.raise_for_errors()
        self.assertEqual(generate.call_count, 2)
        self.assertEqual(logger.invalid_proposals, 1)
        self.assertEqual(logger.valid_proposals, 1)
        self.assertEqual(result.best_candidate, {"summary_instructions": "better"})
        self.assertEqual({instruction for _, instruction in self.summarizer.calls}, {"initial", "better"})

    def test_real_gepa_skips_capped_reflection_once_then_accepts_next_policy(self):
        reflector = FrozenLM.__new__(FrozenLM)
        reflector.reflection_max_new_tokens = 2048
        outputs = [
            ReflectionOutputError("Reflection reached its output limit without EOS", reason="output_capped"),
            "Final policy:\n```\nbetter\n```",
        ]
        with tempfile.TemporaryDirectory() as directory, \
                patch.object(reflector, "_generate", side_effect=outputs) as generate:
            logger = SearchLogger(Path(directory) / "gepa.log")
            result = optimize(
                seed_candidate=self.candidate, trainset=[example(identifier="train")],
                valset=[example(identifier="validation")], adapter=self.adapter,
                reflection_lm=reflector, reflection_prompt_template=SUMMARY_REFLECTION_TEMPLATE,
                reflection_minibatch_size=1, max_metric_calls=5, logger=logger, seed=42,
                raise_on_exception=True,
            )
            logger.raise_for_errors()
        self.assertEqual(generate.call_count, 2)
        self.assertEqual(logger.errors, [])
        self.assertEqual(logger.invalid_proposals, 1)
        self.assertEqual(logger.valid_proposals, 1)
        self.assertEqual(result.total_metric_calls, 5)
        self.assertEqual(result.best_candidate, {"summary_instructions": "better"})

    def test_feedback_does_not_invalidate_prior_candidates_or_short_answers(self):
        prior = {"summary_instructions": "Infer preferences from user history while preserving clarity and precision."}
        row = example()
        self.adapter.evaluate([row], prior)
        row.reward_pair.prompt = prior["summary_instructions"]
        row.reward_pair.chosen, row.reward_pair.rejected = "Yes, be concise.", ""
        batch = self.adapter.evaluate([row], self.candidate, capture_traces=True)
        self.adapter.make_reflective_dataset(self.candidate, batch, ["summary_instructions"])
        # Prior valid instructions stay usable even if newly seen target text overlaps.
        self.adapter.evaluate([row], prior)
        self.adapter.evaluate([row], {"summary_instructions": "Yes, be concise."})

    def test_gepa_can_score_and_select_instructions_containing_feedback_examples(self):
        row = example()
        copied = "The violet mechanical elephant carefully crossed the narrow bridge at midnight."
        row.reward_pair.chosen = copied
        self.reward.score = lambda summary, *args: ((1.0, -1.0) if summary == copied else (-1.0, 1.0))
        with tempfile.TemporaryDirectory() as directory:
            result = optimize(
                seed_candidate=self.candidate, trainset=[row], valset=[example()],
                adapter=self.adapter, reflection_lm=lambda prompt: f"```\n{copied}\n```",
                reflection_prompt_template=SUMMARY_REFLECTION_TEMPLATE,
                reflection_minibatch_size=1, max_metric_calls=4,
                run_dir=directory, seed=42, raise_on_exception=True,
            )
        self.assertEqual(result.best_candidate, {"summary_instructions": copied})


if __name__ == "__main__":
    unittest.main()
