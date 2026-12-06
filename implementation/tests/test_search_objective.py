"""Check loss-aligned selection, numerical stability, and diagnostic reporting."""

from contextlib import redirect_stdout
import io
import json
import math
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from gepa import optimize
from openrlhf.models import PairWiseLoss
import torch

from experiment.adapter import LOG_PROBABILITY_FLOOR, SummaryAdapter
from experiment.run import evaluate, search_summary
from experiment.run import main as run_main
from experiment.batch import run_command
from experiment.search_adapter import SearchAdapter
from experiment.scoring import LEGACY_REWARD_ARITHMETIC, PLUS_REWARD_ARITHMETIC, pair_preference_scores
from experiment.summary import SummaryOutputError
from test_adapter import Summarizer, example


class SearchObjectiveTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(redirect_stdout(io.StringIO()))
        self.reward = SimpleNamespace(score=lambda *args: (0.0, 0.0))
        self.base = SummaryAdapter(Summarizer(), self.reward)
        self.candidate = {"summary_instructions": "seed"}

    def test_log_probability_is_stable_at_ties_and_extreme_margins(self):
        for margin, logp, probability, correct in (
            (0, -math.log(2), .5, 0.0), (1000, 0.0, 1.0, 1.0), (-1000, -1000.0, 0.0, 0.0),
        ):
            with self.subTest(margin=margin):
                self.reward.score = lambda *args: (margin, 0.0)
                batch = self.base.evaluate([example()], self.candidate, capture_traces=True)
                self.assertEqual(batch.scores, [max(LOG_PROBABILITY_FLOOR, logp)])
                self.assertEqual(batch.outputs[0]["log_probability"], logp)
                self.assertEqual(batch.objective_scores[0],
                                 {"probability": probability, "accuracy": correct, "log_probability": logp})
        self.assertEqual(self.base.perfect_score, 0.0)

    def test_failed_summary_loses_to_even_a_confidently_wrong_valid_summary(self):
        search = SearchAdapter(self.base, "seed")
        search.reject_instruction("broken", SummaryOutputError("empty"))
        failure = search.evaluate([example()], {"summary_instructions": "broken"})
        self.reward.score = lambda *args: (-1000.0, 0.0)
        valid = search.evaluate([example()], self.candidate)
        self.assertLess(failure.scores[0], valid.scores[0])
        self.assertTrue(failure.outputs[0]["selection_penalty"])
        self.assertIsNone(failure.outputs[0]["log_probability"])

    def test_paper_adapter_matches_native_plus_pairwise_loss(self):
        adapter = SummaryAdapter(Summarizer(), self.reward, reward_arithmetic=PLUS_REWARD_ARITHMETIC)
        # First pair is from the seed-42 UF-P4 archive. For the second pair
        # sigmoid rounds to .5 in BF16 while strict reward ranking is correct.
        for chosen, rejected in ((-0.314453125, -0.291015625), (2**-12, 0.), (0., 0.), (-100., 1.)):
            with self.subTest(chosen=chosen, rejected=rejected):
                self.reward.score = lambda *args: (chosen, rejected)
                batch = adapter.evaluate([example()], self.candidate)
                c, r = torch.tensor([chosen, rejected], dtype=torch.bfloat16)
                expected = -PairWiseLoss()(c, r).item()
                self.assertEqual(batch.outputs[0]["log_probability"], expected)
                self.assertEqual(batch.scores, [max(-10., expected)])
                self.assertEqual(batch.outputs[0]["probability"], torch.sigmoid(c - r).item())
                self.assertEqual(batch.outputs[0]["accuracy"], float(chosen > rejected))
        self.assertEqual(pair_preference_scores(-0.314453125, -0.291015625,
                                                reward_arithmetic=PLUS_REWARD_ARITHMETIC)["search_score"], -0.703125)
        self.assertAlmostEqual(pair_preference_scores(-0.314453125, -0.291015625)["search_score"], -0.7049345935391773)

    def test_real_gepa_favors_balanced_probabilities_over_one_confident_error(self):
        # Raw probability favors (.99, .20) over (.58, .58), while log probability
        # correctly favors the latter. Exercise screening and final selection.
        rows = [example(identifier=str(i)) for i in range(2)]
        for i, row in enumerate(rows):
            row.reward_pair.prompt = str(i)

        def score(summary, prompt, *_args):
            probability = (.99, .20)[int(prompt)] if summary == "seed" else .58
            return math.log(probability / (1 - probability)), 0.0

        self.reward.score = score
        with tempfile.TemporaryDirectory() as directory:
            result = optimize(
                seed_candidate=self.candidate, trainset=rows, valset=rows,
                adapter=SearchAdapter(self.base, "seed"), reflection_lm=lambda _: "```balanced```",
                reflection_minibatch_size=2, max_metric_calls=8,
                perfect_score=self.base.perfect_score, run_dir=directory, seed=42,
                raise_on_exception=True,
            )
            self.assertEqual(result.best_candidate, {"summary_instructions": "balanced"})
            summary = search_summary(result, SimpleNamespace(valid_proposals=1, invalid_proposals=0),
                                     "seed", search_objective="log_probability")
            self.assertGreater(summary["selected_objective_score"], summary["seed_objective_score"])
            self.assertAlmostEqual(summary["seed_preference_probability"], .595)
            self.assertAlmostEqual(summary["selected_preference_probability"], .58)
            self.assertEqual((summary["seed_accuracy"], summary["selected_accuracy"]), (.5, 1.0))
            metrics = evaluate(self.base, rows, "seed", Path(directory) / "predictions.json")
            self.assertAlmostEqual(metrics["mean_preference_probability"], .595)
            self.assertAlmostEqual(metrics["mean_objective_score"], (math.log(.99) + math.log(.20)) / 2)
            self.assertEqual(metrics["accuracy"], .5)
            self.assertEqual(len(json.loads((Path(directory) / "predictions.json").read_text())), 2)

    def test_log_probability_is_default_and_probability_requires_explicit_legacy_setting(self):
        self.assertEqual(self.base.search_objective, "log_probability")
        self.assertEqual(self.base.evaluate([example()], self.candidate).scores, [-math.log(2)])
        old = SummaryAdapter(Summarizer(), self.reward, search_objective="probability")
        self.assertEqual(old.evaluate([example()], self.candidate).scores, [.5])
        self.assertEqual((old.perfect_score, old.invalid_score), (1.0, 0.0))
        with self.assertRaisesRegex(ValueError, "Unknown search objective"):
            SummaryAdapter(Summarizer(), self.reward, search_objective="typo")

    def test_every_dataset_method_and_protocol_defaults_to_log_probability(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for dataset in ("uf-p-2", "uf-p-4", "prism"):
                source = root / "data/upstream/data" / dataset / "train.jsonl"
                source.parent.mkdir(parents=True)
                source.write_text('{}\n' * 256)
                for method in ("fixed", "none", "gepa"):
                    for protocol in ("development", "plus-paper"):
                        with self.subTest(dataset=dataset, method=method, protocol=protocol), \
                                patch("experiment.run.ROOT", root), patch("experiment.run.run") as run, \
                                patch("sys.argv", ["run", "--dataset", dataset, "--method", method,
                                                   "--protocol", protocol, "--prepare-only"]):
                            run_main()
                            self.assertEqual(run.call_args.args[0].search_objective, "log_probability")
                            expected = PLUS_REWARD_ARITHMETIC if protocol == "plus-paper" else LEGACY_REWARD_ARITHMETIC
                            self.assertEqual(run.call_args.args[0].reward_arithmetic, expected)

    def test_saved_batch_objectives_are_preserved(self):
        for setting, expected in ((None, "probability"), ("probability", "probability"),
                                  ("log_probability", "log_probability")):
            with self.subTest(setting=setting):
                config = {}
                if setting is not None:
                    config["search_objective"] = setting
                original = dict(config)
                command = run_command(config)
                self.assertEqual(command[command.index("--search-objective") + 1], expected)
                self.assertEqual(config, original)


if __name__ == "__main__":
    unittest.main()
