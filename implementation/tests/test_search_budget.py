"""Exercise the actual GEPA budget loop with deterministic CPU-only fixtures."""

from contextlib import redirect_stdout
import io
from pathlib import Path
import tempfile
import unittest

from gepa import EvaluationBatch, optimize

from experiment.run import SearchLogger

ROLLOUT_SIZE = 256
FULL_SEARCH_BUDGET = 2090


class BudgetAdapter:
    propose_new_texts = None

    def __init__(self):
        self.full_evaluations = []
        self.metric_calls = 0

    def evaluate(self, batch, candidate, capture_traces=False):
        instruction = candidate["summary_instructions"]
        score = 0.5 if instruction == "seed" else (
            0.1 if instruction.startswith("bad-") else 0.5 + int(instruction.split("-")[-1]) / 100
        )
        if len(batch) == ROLLOUT_SIZE:
            self.full_evaluations.append(instruction)
        self.metric_calls += len(batch)
        return EvaluationBatch(
            outputs=[{"score": score} for _ in batch],
            scores=[score for _ in batch],
            trajectories=[{"score": score} for _ in batch] if capture_traces else None,
        )

    def make_reflective_dataset(self, candidate, eval_batch, components_to_update):
        return {component: [{"Feedback": "Propose the next deterministic instruction."}]
                for component in components_to_update}


class BudgetReflector:
    def __init__(self, outcomes):
        self.outcomes = outcomes
        self.calls = 0

    def __call__(self, prompt):
        self.calls += 1
        outcome = self.outcomes[self.calls - 1]
        if outcome == "malformed":
            return "```\n\n```"
        return f"```\n{'good' if outcome == 'improve' else 'bad'}-{self.calls}\n```"


class SearchBudgetTests(unittest.TestCase):
    def search(self, budget, outcomes, max_proposals=0):
        adapter, reflector = BudgetAdapter(), BudgetReflector(outcomes)
        rollout = list(range(ROLLOUT_SIZE))
        with tempfile.TemporaryDirectory() as directory, redirect_stdout(io.StringIO()):
            logger = SearchLogger(Path(directory) / "gepa.log")
            result = optimize(
                seed_candidate={"summary_instructions": "seed"},
                trainset=rollout, valset=rollout, adapter=adapter,
                reflection_lm=reflector, reflection_minibatch_size=3,
                max_metric_calls=budget, cache_evaluation=False, seed=42,
                raise_on_exception=True, logger=logger, display_progress_bar=False,
                stop_callbacks=lambda state: bool(logger.errors) or (
                    max_proposals > 0 and logger.valid_proposals + logger.invalid_proposals >= max_proposals
                ),
            )
            logger.raise_for_errors()
        self.assertEqual(result.total_metric_calls, adapter.metric_calls)
        return result, adapter, reflector, logger

    def test_budget_covers_the_incumbent_and_screened_challengers_on_the_rollout(self):
        for budget, challengers in ((518, 1), (1042, 3), (1566, 5), (FULL_SEARCH_BUDGET, 7)):
            with self.subTest(budget=budget):
                result, adapter, reflector, logger = self.search(budget, ["improve"] * 8)
                self.assertEqual(adapter.full_evaluations,
                                 ["seed"] + [f"good-{i}" for i in range(1, challengers + 1)])
                self.assertEqual(reflector.calls, challengers)
                self.assertEqual(logger.valid_proposals, challengers)
                self.assertEqual(result.total_metric_calls, ROLLOUT_SIZE * (1 + challengers) + 6 * challengers)

    def test_one_failed_or_malformed_screen_can_precede_seven_full_challengers(self):
        for failure in ("malformed", "fail"):
            with self.subTest(failure=failure):
                result, adapter, reflector, logger = self.search(FULL_SEARCH_BUDGET, [failure] + ["improve"] * 7)
                self.assertEqual(adapter.full_evaluations, ["seed"] + [f"good-{i}" for i in range(2, 9)])
                self.assertEqual(reflector.calls, 8)
                self.assertEqual((logger.valid_proposals, logger.invalid_proposals),
                                 (7, 1) if failure == "malformed" else (8, 0))
                # Malformed attempts score the parent only; valid screens score both.
                self.assertEqual(result.total_metric_calls, FULL_SEARCH_BUDGET + (3 if failure == "malformed" else 6))

    def test_eight_unsuccessful_attempts_stop_before_metric_threshold(self):
        outcomes = ["malformed", "fail"] * 4
        result, adapter, reflector, logger = self.search(FULL_SEARCH_BUDGET, outcomes, max_proposals=8)
        self.assertEqual(adapter.full_evaluations, ["seed"])
        self.assertEqual(reflector.calls, 8)
        self.assertEqual((logger.valid_proposals, logger.invalid_proposals), (4, 4))
        self.assertEqual(result.total_metric_calls, ROLLOUT_SIZE + 4 * 3 + 4 * 6)
        self.assertLess(result.total_metric_calls, FULL_SEARCH_BUDGET)

    def test_search_continues_after_eight_failed_screens_to_use_metric_budget(self):
        result, adapter, reflector, logger = self.search(FULL_SEARCH_BUDGET, ["fail"] * 10 + ["improve"] * 7)
        self.assertEqual(reflector.calls, 17)
        self.assertEqual(adapter.full_evaluations, ["seed"] + [f"good-{i}" for i in range(11, 18)])
        self.assertEqual(len(result.candidates), 8)
        self.assertGreaterEqual(result.total_metric_calls, FULL_SEARCH_BUDGET)

    def test_failed_screens_still_consume_metric_budget_and_terminate(self):
        for outcome, cost in (("fail", 6), ("malformed", 3)):
            with self.subTest(outcome=outcome):
                result, adapter, reflector, logger = self.search(ROLLOUT_SIZE + 10 * cost, [outcome] * 10)
                self.assertEqual(reflector.calls, 10)
                self.assertEqual(adapter.full_evaluations, ["seed"])
                self.assertEqual(result.best_candidate, {"summary_instructions": "seed"})
                self.assertEqual(result.total_metric_calls, ROLLOUT_SIZE + 10 * cost)


if __name__ == "__main__":
    unittest.main()
