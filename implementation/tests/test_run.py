import argparse
from contextlib import redirect_stderr
import io
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from experiment.run import SearchLogger, main, prepare, run, search_summary, select_search_candidate, select_trainable_candidate
from experiment.prompts import read_prompt0


class RunTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch("experiment.run.execution_manifest", return_value={}))
        self.enterContext(patch.dict("os.environ", {"CS329H_MLFLOW_ENABLED": "0", "MLFLOW_ALLOW_FILE_STORE": "true"}))

    def test_removed_training_recovery_flags_are_rejected_before_execution(self):
        for arguments in (("--resume", "/tmp/old-run"), ("--checkpoint-rounds",), ("--no-checkpoint-rounds",)):
            with self.subTest(arguments=arguments), patch("sys.argv", ["run", *arguments]), \
                    patch("experiment.run.run") as execute, redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as error:
                    main()
                self.assertEqual(error.exception.code, 2)
                execute.assert_not_called()

    def test_no_summary_training_and_evaluation_use_none_in_both_protocols(self):
        for protocol in ("development", "plus-paper"):
            with self.subTest(protocol=protocol), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                source = root / "data/upstream/data/uf-p-2/train.jsonl"
                source.parent.mkdir(parents=True)
                source.write_text("{}\n" * 4)
                trained, scored = [], []

                class RM:
                    def __init__(self, *args, **kwargs):
                        pass

                    def configure_training(self, total_steps, *, schedule):
                        return {"total_optimizer_steps": total_steps, "schedule": schedule}

                    def train_pairs(self, pairs, **kwargs):
                        trained.append(list(pairs))
                        return {"optimizer_steps": 1, "examples": len(pairs)}

                    def score(self, summary, prompt, chosen, rejected):
                        scored.append((summary, prompt))
                        return 1.0, 0.0

                    def parameter_fingerprint(self):
                        return str(len(trained))

                    def save(self, path):
                        pass

                def row(index):
                    pair = SimpleNamespace(prompt=f"target-{index}", chosen="chosen", rejected="rejected")
                    return SimpleNamespace(example_id=str(index), train_pair=pair, reward_pair=pair,
                                           eval_pair=pair, history_messages=[{"role": "user", "content": str(index)}])

                rows, held_out = [row(index) for index in range(4)], [row(100)]
                args = argparse.Namespace(protocol=protocol, dataset="uf-p-2", method="none",
                                          output=str(root / "run"), seed=42, split_seed=42, device="cpu",
                                          deterministic=True, prepare_only=False, summarizer="unused",
                                          reward_model="fake", batch_size=2, rounds=2,
                                          rollout_batch_size=2 if protocol == "plus-paper" else 0,
                                          evaluate_test=True, summary_cache=False, rm_scheduler="constant")
                with patch("experiment.run.ROOT", root), \
                        patch("experiment.run.prepare", return_value=(rows, held_out, held_out, "seed")), \
                        patch("experiment.run.vendored_sources", return_value={}), \
                        patch("experiment.models.RewardModel", RM), \
                        patch("experiment.models.load_frozen_lm", side_effect=AssertionError("Baseline must skip LM")):
                    run(args)
                self.assertEqual(len(trained), 2 if protocol == "plus-paper" else 3)
                self.assertTrue(all(pair[0] is None for pairs in trained for pair in pairs))
                self.assertTrue(scored)
                self.assertTrue(all(summary is None for summary, _ in scored))
                predictions = json.loads((root / "run/test-predictions.json").read_text())
                self.assertEqual([value["summary"] for value in predictions], [""])

    def test_plus_fixed_baseline_preserves_warmup_and_rounds_with_one_schedule(self):
        from experiment.provenance import execution_manifest
        from test_models import write_tiny_model

        summary_calls = []

        class LM:
            model_revision = "pinned-test-summarizer"

            def __init__(self, *args, **kwargs):
                pass

            def summarize(self, *args):
                summary_calls.append(args)
                return "brief"

        pair = SimpleNamespace(prompt="question", chosen="chosen brief", rejected="rejected verbose")
        rows = [SimpleNamespace(example_id=str(index), train_pair=pair, reward_pair=pair,
                                history_messages=[{"role": "user", "content": str(index)}])
                for index in range(4)]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            base = root / "snapshots" / LM.model_revision
            write_tiny_model(base)
            args = argparse.Namespace(
                output=str(root / "run"), dataset="uf-p-2", method="fixed", seed=42, split_seed=42,
                deterministic=True, prepare_only=False, device="cpu", summarizer=str(base),
                reward_model=str(base), learning_rate=1e-3, epochs=1,
                batch_size=1, rounds=2, rm_scheduler="plus", evaluate_test=False,
                max_input_tokens=256, max_reward_tokens=256, summary_tokens=32,
            )
            with patch("experiment.run.prepare", return_value=(rows, rows[:1], [], "seed")), \
                    patch("experiment.run.execution_manifest", execution_manifest), \
                    patch("experiment.models.FrozenLM", LM), \
                    patch.dict("os.environ", {"CS329H_MLFLOW_ENABLED": "1", "MLFLOW_ALLOW_FILE_STORE": "true",
                                              "MLFLOW_TRACKING_URI": (root / "mlruns").as_uri()}), \
                    patch("gepa.optimize", side_effect=AssertionError("Fixed baseline must not search")):
                run(args)
                retry = argparse.Namespace(**vars(args))
                retry.output = str(root / "restart")
                run(retry)
            # Both independent runs generate all warmup, training and validation rows.
            self.assertEqual(len(summary_calls), 2 * (len(rows) + 2 * (len(rows) + 1)))
            reuse = json.loads((root / "restart/summary-cache.json").read_text())
            self.assertEqual((reuse["reused_examples"], reuse["missing_examples"]), (0, 4))
            metrics = json.loads((root / "run/metrics.json").read_text())
            retry_metrics = json.loads((root / "restart/metrics.json").read_text())
            self.assertEqual(retry_metrics["warmup"]["parameter_sha256"], metrics["warmup"]["parameter_sha256"])
            plan = json.loads((root / "run/rm-training.json").read_text())
            self.assertEqual(metrics["warmup"]["optimizer_steps"], 4)
            self.assertEqual(metrics["warmup"]["examples"], 4)
            self.assertEqual(plan["total_optimizer_steps"], 12)
            self.assertEqual(plan["total_pair_exposures"], 12)
            self.assertEqual([metrics["warmup"]["phase_seed"],
                              *[r["rm_train"]["phase_seed"] for r in metrics["rounds"]]], [42, 43, 44])
            trained = metrics["rounds"][-1]["rm_train"]
            self.assertEqual(trained["optimizer_steps"], 4)
            self.assertEqual(trained["examples"], 4)
            self.assertEqual(metrics["warmup"]["learning_rates_used"][0], 0)
            self.assertAlmostEqual(metrics["warmup"]["learning_rates_used"][1], 1e-3)
            self.assertEqual(trained["global_step_before"], 8)
            self.assertEqual(trained["global_step_after"], 12)
            self.assertAlmostEqual(trained["next_learning_rate"], 1e-4)
            self.assertNotEqual(trained["parameter_sha256"], metrics["warmup"]["parameter_sha256"])
            self.assertTrue((root / "run/reward-model/config.json").exists())
            from mlflow import MlflowClient

            tracking = json.loads((root / "run/mlflow.json").read_text())
            client = MlflowClient(tracking_uri=(root / "mlruns").as_uri())
            tracked = client.get_run(tracking["run_id"])
            self.assertEqual(tracked.info.status, "FINISHED")
            self.assertEqual(tracked.data.metrics["validation/accuracy"], metrics["rounds"][-1]["validation"]["accuracy"])
            self.assertEqual(len(client.get_metric_history(tracking["run_id"], "train/loss")), 12)
            self.assertEqual([m.step for m in client.get_metric_history(tracking["run_id"], "validation/accuracy")], [1, 2])

    def test_single_run_defaults_match_current_comparison(self):
        for method in ("fixed", "gepa"):
            with self.subTest(method=method), patch("sys.argv", ["run", "--method", method]), \
                    patch("experiment.run.run") as execute:
                main()
            args = execute.call_args.args[0]
            self.assertEqual((args.train_limit, args.validation_limit, args.rounds), (1024, 256, 2))
            self.assertEqual((args.batch_size, args.rm_scheduler, args.max_metric_calls), (128, "plus", 2048))

    def test_reflection_defaults_and_legacy_batch_rejection(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            legacy_child = root / "gepa-43"
            plan = {"runs": [
                {"stage": "measurement", "config": {"output": str(legacy_child), "reflection_tokens": 1024,
                                                    "reflection_mode": "direct"}},
                {"stage": "measurement", "config": {"output": str(root / "saved-current"), "reflection_tokens": 1024}},
                {"stage": "measurement", "config": {"output": str(root / "saved-scratchpad"), "reflection_tokens": 1024,
                                                    "reflection_mode": "scratchpad"}},
            ]}
            (root / "plan.json").write_text(json.dumps(plan))
            for name, tokens, expected in (
                ("new-run", None, 2048),
                ("larger-budget", 4096, 4096),
                ("saved-current", None, 1024),
                ("saved-scratchpad", None, 1024),
            ):
                with self.subTest(name=name):
                    args = argparse.Namespace(output=str(root / name), dataset="uf-p-2", method="gepa", seed=43,
                                              prepare_only=True, reflection_tokens=tokens)
                    with patch("experiment.run.prepare", return_value=([], [], [], "PLUS seed")):
                        run(args)
                    config = json.loads((root / name / "config.json").read_text())
                    self.assertNotIn("reflection_mode", config)
                    self.assertEqual(config["reflection_tokens"], expected)
                    self.assertEqual(config["reflection_minibatch_size"], 1)
                    self.assertEqual((root / name / "seed-instruction.txt").read_text(), "PLUS seed\n")
            for name, mode in (("gepa-43", None), ("gepa-43", "scratchpad"), ("direct-run", "direct")):
                with self.subTest(name=name, mode=mode):
                    args = argparse.Namespace(output=str(root / name), dataset="uf-p-2", method="gepa", seed=43,
                                              prepare_only=True, reflection_mode=mode)
                    with self.assertRaisesRegex(ValueError, "no-CoT"), patch("experiment.run.prepare") as prepare_data:
                        run(args)
                    prepare_data.assert_not_called()
                    self.assertFalse((root / name).exists())
            self.assertEqual(json.loads((root / "plan.json").read_text()), plan)

    def test_round_order_fresh_searches_and_no_test_access(self):
        self.check_development_rounds(interrupted=False)

    def test_interrupted_development_search_stops_before_selection_or_update(self):
        self.check_development_rounds(interrupted=True)

    def check_development_rounds(self, *, interrupted):
        events = []
        searches = []
        summaries = []
        trained_summaries = []

        class LM:
            def __init__(self, *args, **kwargs):
                pass

            def summarize(self, history, instruction):
                summaries.append(instruction)
                return f"{instruction} draw {len(summaries)}"

        class RM:
            def __init__(self, *args, **kwargs):
                self.updates = 0

            def train_pairs(self, pairs, **kwargs):
                self.assert_training_pairs(pairs)
                trained_summaries.append([pair[0] for pair in pairs])
                self.updates += 1
                events.append("train")
                return {"optimizer_steps": 1}

            @staticmethod
            def assert_training_pairs(pairs):
                assert all(pair[1].startswith("RM update:") for pair in pairs)

            def configure_training(self, total_steps, *, schedule):
                return {"total_optimizer_steps": total_steps, "schedule": schedule}

            def score(self, summary, prompt, chosen, rejected):
                if prompt == "test target":
                    raise AssertionError("Test target accessed during pilot")
                return 1.0, 0.0

            def save(self, path):
                events.append("save")

            def parameter_fingerprint(self):
                return f"parameters-after-{self.updates}-updates"

        def example(name):
            pair = SimpleNamespace(prompt=name, chosen="preferred", rejected="rejected")
            return SimpleNamespace(
                example_id=name, history_messages=[{"role": "user", "content": "past choices"}],
                train_pair=SimpleNamespace(prompt="RM update:" + name, chosen="training chosen", rejected="training rejected"),
                reward_pair=pair,
            )

        def optimize(**kwargs):
            from experiment.adapter import SUMMARY_REFLECTION_TEMPLATE

            events.append("optimize")
            searches.append((kwargs["run_dir"], kwargs["seed_candidate"]["summary_instructions"]))
            expected_updates = len(searches)
            self.assertEqual(kwargs["adapter"].base.reward_model.updates, expected_updates)
            self.assertEqual(kwargs["reflection_minibatch_size"], 2)
            self.assertNotIn("testset", kwargs)
            self.assertEqual(kwargs["reflection_prompt_template"], SUMMARY_REFLECTION_TEMPLATE)
            self.assertTrue(kwargs["write_agent_state"])
            self.assertEqual(
                (Path(kwargs["run_dir"]).parent / "reflection-template.txt").read_text(),
                SUMMARY_REFLECTION_TEMPLATE + "\n",
            )
            from experiment.models import REFLECTION_SYSTEM
            self.assertEqual((Path(kwargs["run_dir"]).parent / "reflection-system.txt").read_text(),
                             REFLECTION_SYSTEM + "\n")
            return SimpleNamespace(best_candidate={"summary_instructions": f"selected-{len(searches)}"},
                                   total_metric_calls=4 if interrupted else kwargs["max_metric_calls"], best_idx=1,
                                   candidates=[kwargs["seed_candidate"], {"summary_instructions": f"selected-{len(searches)}"}],
                                   val_aggregate_scores=[-0.69, -0.51],
                                   val_subscores=[{0: -0.69}, {0: -0.51}],
                                   val_aggregate_subscores=[{"probability": .5, "accuracy": 0.0},
                                                           {"probability": .6, "accuracy": 1.0}])

        with tempfile.TemporaryDirectory() as directory:
            prompt_path = Path(directory) / "initial prompt.txt"
            prompt_path.write_text("  Compare the chosen and rejected responses.\nUse only supported preferences.\n", encoding="utf-8")
            initial_prompt = read_prompt0(prompt_path)
            args = argparse.Namespace(
                output=str(Path(directory) / "pilot"), dataset="uf-p-2", method="gepa", seed=42,
                prompt0=str(prompt_path),
                split_seed=42, deterministic=True,
                prepare_only=False, device="cpu", max_metric_calls=32, summarizer="local", reward_model="local",
                learning_rate=9e-6, epochs=1, batch_size=8, rounds=2, evaluate_test=False,
                max_input_tokens=15360, max_reward_tokens=16384, summary_tokens=256, reflection_tokens=1024,
                reflection_minibatch_size=2,
            )
            with (
                patch("experiment.run.prepare", return_value=([example("train target"), example("second train target")], [example("val target")], [example("test target")], "seed")),
                patch("experiment.models.FrozenLM", LM),
                patch("experiment.models.RewardModel", RM),
                patch("gepa.optimize", optimize),
            ):
                if interrupted:
                    with self.assertRaisesRegex(RuntimeError, "stopped before its configured limits"):
                        run(args)
                    self.assertEqual(events, ["train", "optimize"])  # Only the development warmup.
                    output = Path(args.output)
                    self.assertEqual(json.loads((output / "status.json").read_text())["state"], "failed")
                    self.assertFalse((output / "validation-0.json").exists())
                    self.assertFalse((output / "selected-instruction.txt").exists())
                    return
                run(args)
            self.assertEqual(events, ["train", "optimize", "train", "optimize", "train", "save"])
            generations = [json.loads(line) for line in
                           (Path(args.output) / "generations.jsonl").read_text().splitlines()]
            self.assertEqual(generations[0]["phase"], "warmup")
            self.assertIsNone(generations[0]["round"])
            scored = [row for row in generations if row["kind"] == "evaluation"]
            self.assertEqual([(row["phase"], row["round"]) for row in scored],
                             [("validation", 0), ("validation", 1)])
            prepared = [row for row in generations if row["phase"] == "train_summary_check"]
            self.assertEqual({row["round"] for row in prepared}, {0, 1})
            for i in range(2):
                self.assertEqual(trained_summaries[i + 1], [row["summary"] for row in prepared if row["round"] == i])
            self.assertNotEqual(searches[0][0], searches[1][0])
            self.assertEqual([seed for _, seed in searches], [initial_prompt, "selected-1"])
            self.assertEqual(summaries[0], initial_prompt)
            self.assertEqual((Path(args.output) / "seed-instruction.txt").read_text(), initial_prompt + "\n")
            self.assertFalse((Path(args.output) / "test-predictions.json").exists())
            provenance = json.loads((Path(args.output) / "provenance.json").read_text())
            metrics = json.loads((Path(args.output) / "metrics.json").read_text())
            self.assertEqual(provenance["reward_initial_sha256"], "parameters-after-0-updates")
            self.assertIn("openrlhf/models/model.py", provenance["plus"]["source_sha256"])
            self.assertIn("src/gepa/__init__.py", provenance["gepa"]["source_sha256"])
            self.assertFalse((Path(args.output) / "plus.patch").exists())
            self.assertFalse((Path(args.output) / "gepa.patch").exists())
            self.assertEqual(metrics["warmup"]["parameter_sha256"], "parameters-after-1-updates")
            self.assertEqual([r["rm_train"]["parameter_sha256"] for r in metrics["rounds"]],
                             ["parameters-after-2-updates", "parameters-after-3-updates"])
            self.assertEqual(json.loads((Path(args.output) / "search-0.json").read_text()),
                             metrics["rounds"][0]["search"])

    def test_prompt0_default_custom_and_early_validation(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            prompt_path = root / "prompt.txt"
            prompt_path.write_text("Custom preferences — preserve detail.\n", encoding="utf-8")
            for name, path, expected in (("default", None, "PLUS seed"),
                                         ("custom", str(prompt_path), "Custom preferences — preserve detail.")):
                args = argparse.Namespace(output=str(root / name), dataset="uf-p-2", method="fixed", seed=42,
                                          prepare_only=True, prompt0=path)
                with patch("experiment.run.prepare", return_value=([], [], [], "PLUS seed")):
                    run(args)
                self.assertEqual((root / name / "seed-instruction.txt").read_text(), expected + "\n")
            for content in ("", " \n\t "):
                prompt_path.write_text(content)
                args = argparse.Namespace(prompt0=str(prompt_path))
                with self.assertRaisesRegex(ValueError, "nonempty instruction"):
                    run(args)  # Validation happens before creating outputs or loading models.
            prompt_path.unlink()
            with self.assertRaisesRegex(ValueError, "Cannot read prompt0"):
                read_prompt0(prompt_path)

    def test_search_objective_gain_can_have_lower_accuracy(self):
        result = SimpleNamespace(
            best_idx=1, candidates=[{"summary_instructions": "seed"}, {"summary_instructions": "new policy"}],
            best_candidate={"summary_instructions": "new policy"},
            val_aggregate_scores=[0.51, 0.525],
            val_subscores=[{0: 0.51, 1: 0.51}, {0: 0.90, 1: 0.15}],
        )
        summary = search_summary(result, SimpleNamespace(valid_proposals=2, invalid_proposals=1), "seed",
                                 search_objective="probability")
        self.assertGreater(summary["selected_preference_probability"], summary["seed_preference_probability"])
        self.assertLess(summary["selected_accuracy"], summary["seed_accuracy"])
        self.assertEqual(summary["invalid_proposals"], 1)

    def test_unusable_prior_winner_is_excluded_from_final_selection(self):
        result = SimpleNamespace(
            best_idx=1, candidates=[{"summary_instructions": "seed"}, {"summary_instructions": "broken"}],
            val_aggregate_scores=[0.6, 0.8], val_subscores=[{0: 0.6}, {0: 0.8}],
        )
        rejected = {"broken": {"error": "empty summary on later training history"}}
        index = select_search_candidate(result, rejected)
        summary = search_summary(result, SimpleNamespace(valid_proposals=1, invalid_proposals=0), "seed",
                                 selected_index=index, rejected_instructions=rejected, search_objective="probability")
        self.assertEqual(index, 0)
        self.assertEqual(summary["selected_preference_probability"], 0.6)
        self.assertEqual(summary["summary_rejected_candidates"], 1)
        self.assertEqual(summary["fully_evaluated_candidates"], 1)
        self.assertFalse(summary["instruction_changed"])

    def test_selected_policy_returns_verified_training_summaries_without_memoization(self):
        from experiment.adapter import SummaryAdapter
        from experiment.search_adapter import SearchAdapter
        from test_search_adapter import Reward, Summarizer, example

        base = SummaryAdapter(Summarizer(), Reward(), memoize_summaries=False)
        search = SearchAdapter(base, "initial")
        result = SimpleNamespace(
            candidates=[{"summary_instructions": text} for text in ("initial", "broken", "better")],
            val_aggregate_scores=[0.5, 0.9, 0.8],
        )
        train = [example("good-row"), example("invalid-row")]
        self.assertEqual(select_trainable_candidate(result, search, train), (2, ["better", "better"]))
        self.assertEqual(set(search.rejected_instructions), {"broken"})
        self.assertEqual(base.reward_model.calls, [])

    def test_training_summary_preparation_keeps_seed_and_runtime_failures_fatal(self):
        from experiment.adapter import SummaryAdapter
        from experiment.search_adapter import SearchAdapter
        from experiment.summary import SummaryOutputError
        from test_search_adapter import Reward, Summarizer, example

        for instruction, error in (("initial", SummaryOutputError("empty seed")),
                                   ("better", RuntimeError("CUDA failed"))):
            with self.subTest(instruction=instruction):
                base = SummaryAdapter(Summarizer(), Reward())
                search = SearchAdapter(base, "initial")
                result = SimpleNamespace(candidates=[{"summary_instructions": instruction}],
                                         val_aggregate_scores=[0.6])
                with patch.object(base.summarizer, "summarize", side_effect=error), self.assertRaises(type(error)):
                    select_trainable_candidate(result, search, [example("row")])
                self.assertEqual(search.rejected_instructions, {})

    def test_batched_reflection_failure_is_fatal_even_if_gepa_retries(self):
        with tempfile.TemporaryDirectory() as directory:
            logger = SearchLogger(Path(directory) / "gepa.log")
            logger.log("Batched reflection failed: worker timeout; retrying")
            with self.assertRaisesRegex(RuntimeError, "not a valid null result"):
                logger.raise_for_errors()

    def test_training_seed_does_not_change_selected_data(self):
        from test_data import example

        training = [example(index) for index in range(30)]
        testing = [example(1000), example(1001)]
        selections = []
        with tempfile.TemporaryDirectory() as directory:
            for seed in (42, 43):
                output = Path(directory) / str(seed)
                output.mkdir()
                args = argparse.Namespace(dataset="uf-p-2", seed=seed, split_seed=42,
                                          validation_fraction=0.2, train_limit=5, validation_limit=3)
                with patch("experiment.run.load_examples", side_effect=[training, testing]), \
                        patch("experiment.run.fingerprint", return_value="source hash"):
                    train, validation, test, instruction = prepare(args, output)
                selections.append(([e.example_id for e in train], [e.example_id for e in validation]))
                self.assertEqual(json.loads((output / "split.json").read_text())["split_seed"], 42)
            self.assertEqual(selections[0], selections[1])
            self.assertFalse(set(selections[0][0]) & set(selections[0][1]))

    def test_gepa_reflection_errors_are_not_reported_as_null_results(self):
        from gepa import optimize
        from experiment.adapter import SummaryAdapter

        class LM:
            def summarize(self, *args):
                return "summary"

            def __call__(self, prompt):
                raise RuntimeError("model context exhausted")

        class RM:
            def score(self, *args):
                return 0.0, 1.0

        pair = SimpleNamespace(prompt="target", chosen="a", rejected="b")
        example = SimpleNamespace(example_id="example", history_messages=[{"role": "user", "content": "history"}], reward_pair=pair)
        with tempfile.TemporaryDirectory() as directory:
            logger = SearchLogger(Path(directory) / "gepa.log")
            optimize(
                seed_candidate={"summary_instructions": "seed"}, trainset=[example], valset=[example],
                adapter=SummaryAdapter(LM(), RM()), reflection_lm=LM(), reflection_minibatch_size=1,
                max_metric_calls=4, logger=logger, stop_callbacks=lambda state: bool(logger.errors),
            )
            with self.assertRaisesRegex(RuntimeError, "not a valid null result"):
                logger.raise_for_errors()

    def test_gepa_skips_one_empty_proposal_and_continues_search(self):
        from gepa import optimize
        from experiment.adapter import SummaryAdapter

        class LM:
            calls = 0

            def summarize(self, *args):
                return "summary"

            def __call__(self, prompt):
                self.calls += 1
                return "```\n\n```" if self.calls == 1 else "```\nInfer preferences from repeated choices.\n```"

        class RM:
            def score(self, *args):
                return 0.0, 1.0

        pair = SimpleNamespace(prompt="target", chosen="a", rejected="b")
        example = SimpleNamespace(example_id="example", history_messages=[{"role": "user", "content": "history"}], reward_pair=pair)
        with tempfile.TemporaryDirectory() as directory:
            lm = LM()
            logger = SearchLogger(Path(directory) / "gepa.log")
            result = optimize(
                seed_candidate={"summary_instructions": "seed"}, trainset=[example], valset=[example],
                adapter=SummaryAdapter(lm, RM()), reflection_lm=lm, reflection_minibatch_size=1,
                max_metric_calls=5, logger=logger, stop_callbacks=lambda state: bool(logger.errors),
            )
            logger.raise_for_errors()
            self.assertGreaterEqual(lm.calls, 2)
            self.assertEqual(logger.invalid_proposals, 1)
            self.assertGreaterEqual(logger.valid_proposals, 1)
            self.assertGreaterEqual(result.total_metric_calls, 5)

    def test_malformed_proposals_are_reported_without_discarding_the_incumbent(self):
        with tempfile.TemporaryDirectory() as directory:
            logger = SearchLogger(Path(directory) / "gepa.log")
            logger.log("Iteration 1: Reflection returned no text updates; skipping proposal for this task.")
            self.assertFalse(logger.errors)  # Individual malformed proposals do not stop the loop.
            logger.raise_for_errors()
            self.assertEqual(logger.invalid_proposals, 1)

    def test_proposal_text_cannot_impersonate_search_events(self):
        with tempfile.TemporaryDirectory() as directory:
            logger = SearchLogger(Path(directory) / "gepa.log")
            logger.log("Iteration 2: Proposed new text for summary_instructions: "
                       "Per-task reflection failed: explain why.\n"
                       "Iteration 3: Reflection returned no text updates; record it.")
            logger.raise_for_errors()
            self.assertEqual((logger.valid_proposals, logger.invalid_proposals), (1, 0))
