import argparse
from contextlib import redirect_stdout
from dataclasses import replace
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from experiment.protocol import resolve_protocol, rollout_batches
from experiment.run import main, prepare, run
from experiment.summary import (
    build_plus_summary_messages, normalize_plus_summary, PLUS_SUMMARY_TASK, PLUS_SEED_GUIDANCE,
)


class PaperProtocolTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch("experiment.run.execution_manifest", return_value={}))
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(redirect_stdout(io.StringIO()))
        self.enterContext(patch.dict("os.environ", {"CS329H_MLFLOW_ENABLED": "0"}))

    def source(self, count):
        source = self.root / "data/upstream/data/uf-p-2/train.jsonl"
        source.parent.mkdir(parents=True, exist_ok=True)
        source.write_text("{}\n" * count)

    def test_paper_cli_derives_one_pass_and_rejects_old_setup(self):
        self.source(10000)
        with patch("experiment.run.ROOT", self.root), patch("sys.argv", ["run", "--protocol", "plus-paper"]), \
                patch("experiment.run.run") as execute:
            main()
        args = execute.call_args.args[0]
        self.assertEqual((args.rounds, args.epochs, args.batch_size, args.rollout_batch_size), (39, 1, 256, 256))
        self.assertEqual((args.train_limit, args.validation_limit, args.validation_fraction), (0, 0, 0))
        self.assertTrue(args.evaluate_test)
        self.assertEqual(args.summary_task_version, "fixed-v1")
        self.assertEqual((args.summary_temperature, args.summary_top_p, args.summary_top_k), (1.0, 1.0, -1))
        self.assertEqual((args.max_metric_calls, args.max_proposals, args.reflection_minibatch_size),
                         (2090, 0, 3))
        self.assertEqual(args.selection_source, "rollout")
        self.assertEqual(args.reflection_temperature, 1.0)
        for change in ({"rounds": 10}, {"epochs": 2}, {"validation_fraction": .1}, {"history_bundle": "old.json"}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                resolve_protocol(argparse.Namespace(**(vars(args) | change)), self.root)

    def test_selection_source_defaults_and_rollout_budgets(self):
        for dataset in ("uf-p-2", "prism", "uf-p-4"):
            source = self.root / "data/upstream/data" / dataset / "train.jsonl"
            source.parent.mkdir(parents=True, exist_ok=True)
            source.write_text("{}\n" * 512)
        for dataset in ("uf-p-2", "prism", "uf-p-4"):
            with self.subTest(dataset=dataset):
                args = argparse.Namespace(protocol="plus-paper", dataset=dataset)
                resolve_protocol(args, self.root)
                self.assertEqual((args.selection_source, args.max_metric_calls), ("rollout", 2090))
        args = argparse.Namespace(protocol="development")
        resolve_protocol(args, self.root)
        self.assertEqual(args.selection_source, "validation")

    def test_saved_explicit_search_budget_is_preserved(self):
        self.source(10000)
        for budget in (518, 1042, 1566):
            args = argparse.Namespace(protocol="plus-paper", dataset="uf-p-2", max_metric_calls=budget,
                                      max_proposals=8, reflection_minibatch_size=3)
            resolve_protocol(args, self.root)
            self.assertEqual(args.max_metric_calls, budget)

    def test_paper_preparation_defaults_to_eval_and_can_inspect_legacy_reward_metadata(self):
        self.source(10000)
        for extra, expected in (([], "eval"), (["--evaluation-pair", "reward"], "reward")):
            with patch("experiment.run.ROOT", self.root), \
                    patch("sys.argv", ["run", "--protocol", "plus-paper", "--prepare-only", *extra]), \
                    patch("experiment.run.run") as execute:
                main()
            self.assertEqual(execute.call_args.args[0].evaluation_pair, expected)
        with self.assertRaisesRegex(ValueError, "requires plus-paper"):
            resolve_protocol(argparse.Namespace(protocol="development", evaluation_pair="eval"), self.root)

    def test_saved_reflection_prompts_validate_and_preserve_content(self):
        from experiment.prompts import read_reflection_prompt

        template = self.root / "reflection.txt"
        template.write_text("Current: <curr_param>\nFeedback: <side_info>\nRevise the procedure.\n")
        self.assertEqual(read_reflection_prompt(template, "template"), template.read_text().strip())
        template.write_text("Missing the feedback placeholder: <curr_param>")
        with self.assertRaisesRegex(ValueError, "Missing placeholder"):
            read_reflection_prompt(template, "template")
        template.write_text("   ")
        with self.assertRaisesRegex(ValueError, "nonempty"):
            read_reflection_prompt(template, "system")

    def test_rollouts_use_each_row_once_with_authors_drop_last(self):
        rows = [SimpleNamespace(example_id=str(i)) for i in range(10000)]
        args = SimpleNamespace(protocol="plus-paper", rollout_batch_size=256, seed=42)
        batches, dropped = rollout_batches(rows, args)
        used = [row.example_id for batch in batches for row in batch]
        self.assertEqual((len(batches), len(used), len(set(used)), len(dropped)), (39, 9984, 9984, 16))
        self.assertEqual(set(used + dropped), {row.example_id for row in rows})
        self.assertEqual((batches, dropped), rollout_batches(rows, args))

    def test_paper_split_records_current_rollout_selection(self):
        from test_data import example, pin_fixture_data

        rows = [example(0), example(1)]
        testing = [replace(example(1000), seed_instruction="Evaluation-only fixture text")]
        self.source(2)
        test_file = self.root / "data/upstream/data/uf-p-2/test.jsonl"
        test_file.write_text("{}\n")
        pin_fixture_data(self.root)
        args = SimpleNamespace(protocol="plus-paper", dataset="uf-p-2", method="gepa", split_seed=42,
                               selection_source="rollout")
        with patch("experiment.run.ROOT", self.root), \
                patch("experiment.run.load_examples", side_effect=[rows, testing]), \
                patch("experiment.run.split_training", side_effect=AssertionError("No extra split")):
            train, held_out, test, instruction = prepare(args, self.root)
        self.assertIs(train, rows)
        self.assertIs(held_out, test)
        self.assertEqual(instruction, rows[0].seed_instruction)
        metadata = json.loads((self.root / "split.json").read_text())
        self.assertEqual(metadata["selection_source"], "rollout")
        self.assertEqual(metadata["split_details"]["selection_source"], "current_rollout_reward_pairs")
        self.assertEqual(metadata["excluded_train_ids"], [])
        self.assertFalse(metadata["split_details"]["additional_validation_split"])
        test_file.write_text("changed\n")
        with patch("experiment.run.ROOT", self.root), self.assertRaisesRegex(ValueError, "pinned PLUS release"):
            prepare(args, self.root)

    def test_original_summary_parse_preserves_long_generated_text(self):
        text = " ".join(f"word{i}" for i in range(65))
        self.assertEqual(normalize_plus_summary("preamble ##Summary assistant " + text), text)
        from experiment.models import FrozenLM
        lm = FrozenLM.__new__(FrozenLM)
        lm.summary_protocol = "plus"
        lm.summary_max_new_tokens = 256
        with patch.object(lm, "_generate", return_value="##Summary " + text) as generate:
            self.assertEqual(lm.summarize([{"role": "user", "content": "history"}], "policy"), text)
        self.assertEqual(generate.call_args.args[0], [{"role": "user", "content": "history\n\npolicy"}])

    def test_fixed_task_survives_guidance_changes_in_single_user_message(self):
        history = [{"role": "user", "content": "Historical question and choices."}]
        for guidance in ("Compare chosen and rejected responses.", "Write 500 words about the last question."):
            with self.subTest(guidance=guidance):
                messages = build_plus_summary_messages(history, guidance, "fixed-v1")
                self.assertEqual(len(messages), 1)
                self.assertEqual(messages[0]["role"], "user")
                self.assertEqual(messages[0]["content"], history[0]["content"] +
                                 "\n\nPreference-extraction guidance:\n" + guidance + "\n\n" + PLUS_SUMMARY_TASK)
        self.assertEqual(history[0]["content"], "Historical question and choices.")

    def test_fixed_task_reflector_preserves_gepa_search_freedom(self):
        from experiment.adapter import FIXED_PLUS_REFLECTION_TEMPLATE
        from gepa.strategies.instruction_proposal import InstructionProposalSignature

        self.assertNotIn(PLUS_SUMMARY_TASK, FIXED_PLUS_REFLECTION_TEMPLATE)
        InstructionProposalSignature.validate_prompt_template(FIXED_PLUS_REFLECTION_TEMPLATE)
        self.assertIn("that user's history", FIXED_PLUS_REFLECTION_TEMPLATE)
        self.assertIn("Reason step by step", FIXED_PLUS_REFLECTION_TEMPLATE)
        self.assertNotIn("three to six", FIXED_PLUS_REFLECTION_TEMPLATE)

    def test_100_word_task_changes_only_limit_and_preserves_history_and_guidance(self):
        self.source(10000)
        with patch("experiment.run.ROOT", self.root), \
                patch("sys.argv", ["run", "--protocol", "plus-paper", "--summary-task-version", "fixed-100-v1"]), \
                patch("experiment.run.run") as execute:
            main()
        self.assertEqual(execute.call_args.args[0].summary_task_version, "fixed-100-v1")
        history = [{"role": "user", "content": "Historical choices."}]
        shorter = build_plus_summary_messages(history, PLUS_SEED_GUIDANCE, "fixed-v1")
        longer = build_plus_summary_messages(history, PLUS_SEED_GUIDANCE, "fixed-100-v1")
        self.assertEqual(longer[0]["content"], shorter[0]["content"].replace("under 50 words", "under 100 words"))

    def alternation(self, *, test_count=2, reflection_minibatch_size=1,
                    max_metric_calls=None, fail_on_new_policy=False, interrupted=False):
        """Run the real loop with a fake LM, RM and GEPA; return what each component saw."""
        self.source(9)
        calls, searches, scored = [], [], []
        test_ids = {str(index) for index in range(100, 100 + test_count)}

        class LM:
            def summarize(self, history, instruction):
                if fail_on_new_policy and instruction == "policy-1":
                    from experiment.summary import SummaryOutputError
                    raise SummaryOutputError("policy unusable on later rollout")
                return instruction

        class RM:
            def __init__(self, *args, **kwargs):
                self.updates = 0

            def configure_training(self, total_steps, *, schedule):
                return {"total_optimizer_steps": total_steps, "schedule": schedule}

            def train_pairs(self, pairs, **kwargs):
                calls.append((pairs, kwargs))
                self.updates += 1
                return {"optimizer_steps": 1, "examples": len(pairs)}

            def score(self, summary, prompt, chosen, rejected):
                scored.append((prompt, self.updates))
                return (-1., 0.) if prompt.startswith("eval ") else (1., 0.)

            def parameter_fingerprint(self):
                return str(self.updates)

            def save(self, path):
                pass

        def row(index):
            pair = SimpleNamespace(prompt=str(index), chosen="a", rejected="b")
            return SimpleNamespace(example_id=str(index), train_pair=pair, reward_pair=pair,
                                   eval_pair=SimpleNamespace(prompt=f"eval {index}", chosen="eval a", rejected="eval b"),
                                   history_messages=[{"role": "user", "content": f"history {index}"}])

        rows, test = [row(i) for i in range(9)], [row(index) for index in range(100, 100 + test_count)]

        def optimize(**kwargs):
            self.assertEqual(kwargs["adapter"].base.search_objective, "log_probability")
            self.assertEqual(kwargs["perfect_score"], 0.0)
            # GEPA scores candidates on this round's rollout only; no test row,
            # test label, or test score has reached any decision so far.
            self.assertIs(kwargs["valset"], kwargs["trainset"])
            self.assertFalse({example.example_id for example in kwargs["valset"]} & test_ids)
            self.assertFalse([prompt for prompt, _ in scored if prompt.startswith("eval ")])
            self.assertEqual(len(kwargs["trainset"]), 2)
            self.assertEqual(kwargs["adapter"].base.reward_model.updates, len(searches))
            self.assertIs(kwargs["adapter"].base.scoring_pair(test[0]), test[0].eval_pair)
            self.assertIs(kwargs["adapter"].base.scoring_pair(kwargs["trainset"][0]), kwargs["trainset"][0].reward_pair)
            evaluation = kwargs["adapter"].evaluate(kwargs["valset"], kwargs["seed_candidate"], capture_traces=True)
            self.assertTrue(all(output["scored_pair"] == "reward" for output in evaluation.outputs))
            with self.assertRaisesRegex(ValueError, "current training rollout"):
                kwargs["adapter"].evaluate(test, kwargs["seed_candidate"], capture_traces=False)
            searches.append(kwargs["seed_candidate"]["summary_instructions"])
            calls_used = 6 if interrupted else kwargs["max_metric_calls"]
            return SimpleNamespace(best_idx=1, total_metric_calls=calls_used,
                                   candidates=[kwargs["seed_candidate"], {"summary_instructions": f"policy-{len(searches)}"}],
                                   val_aggregate_scores=[-.69, -.51], val_subscores=[{0: -.69}, {0: -.51}],
                                   val_aggregate_subscores=[{"probability": .5, "accuracy": 0.0},
                                                           {"probability": .6, "accuracy": 1.0}])

        args = argparse.Namespace(protocol="plus-paper", output=str(self.root / "run"), dataset="uf-p-2",
                                  method="gepa", seed=42, split_seed=42, deterministic=True, device="cpu",
                                  prepare_only=False, summarizer="fake", reward_model="fake", batch_size=2,
                                  rollout_batch_size=2, rm_scheduler="plus", reflection_minibatch_size=reflection_minibatch_size,
                                  evaluation_pair="eval", max_metric_calls=max_metric_calls)
        with patch("experiment.run.ROOT", self.root), \
                patch("experiment.run.prepare", return_value=(rows, test, test, "seed")), \
                patch("experiment.run.vendored_sources", return_value={}), \
                patch("experiment.models.load_frozen_lm", return_value=LM()), \
                patch("experiment.models.RewardModel", RM), patch("gepa.optimize", optimize):
            run(args)
        output = self.root / "run"
        self.assertEqual(searches, [PLUS_SEED_GUIDANCE, "policy-1", "policy-2", "policy-3"])
        self.assertEqual(len(calls), 4)
        for index, (pairs, options) in enumerate(calls):
            self.assertEqual({pair[0] for pair in pairs}, {searches[index]})
            self.assertEqual((options["epochs"], options["batch_size"], options["shuffle"]), (1, 2, False))
        self.assertEqual(len({pair[1] for pairs, _ in calls for pair in pairs}), 8)
        plan = json.loads((output / "rm-training.json").read_text())
        self.assertEqual((plan["warmup_epochs"], plan["total_optimizer_steps"], plan["total_pair_exposures"]), (0, 4, 8))
        self.assertEqual(len(plan["dropped_train_ids"]), 1)
        metrics = json.loads((output / "metrics.json").read_text())
        self.assertEqual(metrics["warmup"]["optimizer_steps"], 0)
        self.assertEqual(metrics["test"]["accuracy"], 0.0)
        self.assertEqual(metrics["test"]["scored_pair"], "eval")
        self.assertTrue(all(row["scored_pair"] == "eval" for row in
                            json.loads((output / "test-predictions.json").read_text())))
        self.assertEqual((output / "test-predictions.json").read_text(), (output / "evaluation-3.json").read_text())
        self.assertFalse((output / "validation-3.json").exists())
        return metrics, scored, output

    def test_alternation_has_no_warmup_and_rm_uses_pre_update_rollout(self):
        metrics, scored, output = self.alternation()
        self.assertEqual(metrics["test"], metrics["rounds"][-1]["evaluation"])
        self.assertEqual(metrics["selection_source"], "rollout")
        recipe = json.loads((output / "recipe.json").read_text())
        self.assertEqual(recipe["reflection_policy_parser"], "explicit-boundaries-v2")
        self.assertEqual(json.loads((output / "config.json").read_text())["reflection_policy_parser"],
                         recipe["reflection_policy_parser"])
        self.assertEqual((recipe["selection_source"], recipe["selection_pair"], recipe["test_evaluations"]),
                         ("rollout", "reward", "final_round_only"))
        # The official test rows are scored once, after the final RM update.
        self.assertEqual(["evaluation" in record for record in metrics["rounds"]], [False, False, False, True])
        self.assertEqual([path.name for path in output.glob("evaluation-*.json")], ["evaluation-3.json"])
        test_scores = [(prompt, updates) for prompt, updates in scored if prompt.startswith("eval ")]
        self.assertEqual(sorted(prompt for prompt, _ in test_scores), ["eval 100", "eval 101"])
        self.assertEqual({updates for _, updates in test_scores}, {4})

    def test_rollout_budget_is_independent_of_official_test_size(self):
        metrics, scored, _ = self.alternation(test_count=2000)
        self.assertEqual(metrics["test"]["examples"], 2000)
        test_scores = [(prompt, updates) for prompt, updates in scored if prompt.startswith("eval ")]
        self.assertEqual(len(test_scores), 2000)
        self.assertEqual({updates for _, updates in test_scores}, {4})

    def test_future_rollout_failure_does_not_change_previous_winning_instruction(self):
        with self.assertRaisesRegex(Exception, "policy unusable on later rollout"):
            self.alternation(fail_on_new_policy=True)
        output = self.root / "run"
        metrics = json.loads((output / "metrics.json").read_text())
        self.assertEqual(len(metrics["rounds"]), 1)
        self.assertEqual(metrics["rounds"][0]["search"]["selected_candidate"], 1)
        self.assertEqual((output / "instruction-0.txt").read_text().strip(), "policy-1")
        self.assertEqual(json.loads((output / "summary-rejections-0.json").read_text()), {})
        self.assertFalse(list(output.glob("evaluation-*.json")))

    def test_interrupted_paper_search_stops_before_rm_training_and_evaluation(self):
        with self.assertRaisesRegex(RuntimeError, "stopped before its configured limits"):
            self.alternation(interrupted=True)
        output = self.root / "run"
        metrics = json.loads((output / "metrics.json").read_text())
        self.assertEqual(metrics["rounds"], [])
        messages = [json.loads(line)["message"] for line in (output / "events.jsonl").read_text().splitlines()]
        self.assertNotIn("Preparing RM summary", messages)
        self.assertFalse(list(output.glob("evaluation-*.json")))

    def test_reflection_batch_must_fit_current_rollout_before_model_startup(self):
        with patch("experiment.models.load_frozen_lm") as loader:
            with self.assertRaisesRegex(ValueError, "current training rollout"):
                self.alternation(reflection_minibatch_size=3)
            loader.assert_not_called()

    def test_insufficient_selection_budget_fails_before_model_startup(self):
        with self.assertRaisesRegex(ValueError, "2\\*selection_rows"):
            self.alternation(max_metric_calls=5)

    def test_new_execution_rejects_reward_pair_reporting_before_creating_output(self):
        self.source(512)
        args = argparse.Namespace(protocol="plus-paper", dataset="uf-p-2", method="gepa",
                                  evaluation_pair="reward", output=str(self.root / "run"))
        with patch("experiment.run.ROOT", self.root), patch("experiment.run.prepare") as prepare_data:
            with self.assertRaisesRegex(ValueError, "evaluation_pair=eval"):
                run(args)
            prepare_data.assert_not_called()
        self.assertFalse((self.root / "run").exists())

    def test_cli_execution_refuses_incompatible_reporting_before_loading_data_or_models(self):
        self.source(512)
        with patch("experiment.run.ROOT", self.root), \
                patch("sys.argv", ["run", "--protocol", "plus-paper", "--method", "gepa",
                                   "--evaluation-pair", "reward"]), \
                patch("experiment.run.prepare") as prepare_data, \
                self.assertRaisesRegex(ValueError, "evaluation_pair=eval"):
            main()
        prepare_data.assert_not_called()
