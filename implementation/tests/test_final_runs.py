"""CPU-only orchestration checks: no model loading, training, or network calls."""

from contextlib import redirect_stdout
from copy import deepcopy
import io
import json
import shutil
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from experiment import final_runs
from experiment.provenance import json_digest
from experiment.scoring import preference_scores
from experiment.test_scores import prediction_metrics
from test_data import pin_fixture_data


class FinalRunTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from test_models import write_tiny_model
        from experiment.models import RewardModel
        cls.artifacts = cls.enterClassContext(tempfile.TemporaryDirectory())
        base = Path(cls.artifacts) / "base"
        write_tiny_model(base)
        cls.checkpoint = Path(cls.artifacts) / "reward-model"
        with redirect_stdout(io.StringIO()):
            model = RewardModel(str(base), device="cpu")
            model.save(cls.checkpoint)
            cls.parameter_hash = model.parameter_fingerprint()

    def setUp(self):
        self.directory = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.root = self.directory / "implementation"
        self.root.mkdir()
        self.batch = self.directory / "batch"
        self.enterContext(redirect_stdout(io.StringIO()))
        self.examples = [SimpleNamespace(example_id="test:0"), SimpleNamespace(example_id="test:1")]
        self.train = [SimpleNamespace(example_id=f"train:{index}") for index in range(512)]
        self.enterContext(patch("experiment.final_runs.load_examples", side_effect=lambda path, dataset:
                                self.train if path.name == "train.jsonl" else self.examples))
        for dataset in final_runs.DATASETS:
            data = self.root / "data/upstream/data" / dataset
            data.mkdir(parents=True)
            (data / "test.jsonl").write_text("released test fixture\n")
            (data / "train.jsonl").write_text("released train fixture\n")
        pin_fixture_data(self.root)

    def test_collect_rejects_changed_release_even_if_plan_matches_it(self):
        data = self.root / "data/upstream/data/uf-p-2/test.jsonl"
        data.write_text("replaced before preparation\n")
        spec = self.make_plan()["runs"][0]
        self.complete(spec)
        with self.assertRaisesRegex(ValueError, "uf-p-2/test.jsonl differs from the pinned PLUS release"):
            final_runs.collect_run(spec, root=self.root)

    def config(self, dataset, output):
        return dict(dataset=dataset, output=str(output), prepare_only=False, method="gepa", seed=42,
                    protocol="plus-paper", evaluation_pair="eval", search_objective="log_probability",
                    selection_source="rollout", rollout_batch_size=256, reflection_minibatch_size=3,
                    max_metric_calls=2090, rounds=2, evaluate_test=True,
                    train_limit=0, validation_limit=0, validation_fraction=0, epochs=1, batch_size=256,
                    summarizer="Qwen/Qwen2.5-3B-Instruct", reward_model="Qwen/Qwen2.5-0.5B-Instruct",
                    max_input_tokens=15360, max_reward_tokens=16384, deterministic=True,
                    generation_backend="vllm", device="cuda",
                    learning_rate=9e-6, max_proposals=0,
                    summary_tokens=256, reflection_tokens=2048,
                    summary_temperature=1.0, summary_top_p=1.0, summary_top_k=-1,
                    reflection_temperature=1.0, reflection_top_p=1.0, reflection_top_k=-1,
                    rm_scheduler="plus", summary_task_version="fixed-prism-v1" if dataset == "prism" else "fixed-v1")

    def training(self, config):
        batches, dropped = final_runs.rollout_batches(self.train, SimpleNamespace(**config))
        return {"protocol": "plus-paper", "train_examples": len(self.train), "warmup_epochs": 0,
                "schedule": "plus", "initial_lr": 9e-6, "min_lr": 0.1 * 9e-6, "warmup_steps": 1,
                "epochs_per_round": 1, "rounds": len(batches), "rollout_batch_size": 256,
                "effective_pair_batch_size": 256, "total_pair_exposures": 256 * len(batches),
                "total_optimizer_steps": len(batches), "episodes": 1, "drop_last": True,
                "rm_summary_timing": "before_prompt_update",
                "rollout_ids": [[row.example_id for row in batch] for batch in batches],
                "dropped_train_ids": dropped}

    def make_plan(self):
        self.batch.mkdir()
        runs = []
        for dataset, (_, baseline) in final_runs.DATASETS.items():
            output = self.batch / "runs" / dataset / "attempt-001"
            output.parent.mkdir(parents=True)
            data = self.root / "data/upstream/data" / dataset
            training = self.training(self.config(dataset, output))
            runs.append({"dataset": dataset, "config": self.config(dataset, output),
                         "plus_reference_accuracy_percent": baseline,
                         "execution_inputs": {"schema_version": 1, "source": "pinned",
                                              "rollout_sha256": json_digest({key: training[key] for key in
                                                                                             ("rollout_ids", "dropped_train_ids")}),
                                              "experiment_source_sha256": {"run.py": "pinned-code"},
                                              "data_sha256": {f"{kind}.jsonl": final_runs.digest(data / f"{kind}.jsonl")
                                                              for kind in ("train", "test")}},
                         "attempts": [{"output": str(output), "command": ["fake-train", dataset], "started": None}]})
        plan = dict(schema_version=1, preparation_complete=True, seed=42, runs_per_dataset=1,
                    root=str(self.root), runs=runs)
        final_runs.atomic_json(self.batch / "plan.json", plan)
        return plan

    def complete(self, spec, output=None):
        run = Path(output or spec["attempts"][-1]["output"])
        run.mkdir()
        config = spec["config"] | {"output": str(run)}
        predictions = [{"example_id": row.example_id, "scored_pair": "eval", "summary": "Prefers clarity.",
                        "chosen_reward": margin, "rejected_reward": 0., "margin": margin,
                        **preference_scores(margin, "log_probability")}
                       for row, margin in zip(self.examples, (1., -1.), strict=True)]
        aggregate = prediction_metrics(predictions, "log_probability", "eval")
        # Rollout selection: test is scored once, after the final round.
        metrics = {"protocol": "plus-paper", "selection_source": "rollout", "evaluation_source": "official_test",
                   "warmup": {"examples": 0, "optimizer_steps": 0, "parameter_sha256": "a" * 64},
                   "test": dict(aggregate),
                   "rounds": [{"round": 0}, {"round": 1, "evaluation": aggregate}]}
        incoming = final_runs.seed_guidance(config["summary_task_version"])
        training = self.training(config)
        (run / "seed-instruction.txt").write_text(incoming + "\n")
        for index, record in enumerate(metrics["rounds"]):
            selected = f"Compare choices in context {index}."
            directory = run / f"gepa-round-{index}"
            directory.mkdir()
            calls = config["max_metric_calls"] + 2
            final_runs.atomic_json(directory / "gepa_state.json", {"total_metric_calls": calls})
            final_runs.atomic_json(directory / "candidates.json", [{"summary_instructions": s} for s in (incoming, selected)])
            search = {"search_objective": "log_probability", "fully_evaluated_candidates": 2,
                      "fully_evaluated_challengers": 1, "selected_candidate": 1, "instruction_changed": True,
                      "stop_reasons": ["metric_budget"]}
            for candidate, margin in enumerate((-.25, .25)):
                values = preference_scores(margin, "log_probability")
                iteration = directory / "iterations" / ("seed" if candidate == 0 else "a49ce721")
                (iteration / "outputs").mkdir(parents=True)
                (iteration / "components").mkdir()
                (iteration / "components/summary_instructions.txt").write_text(selected if candidate else incoming)
                details = {key: values[key] for key in ("probability", "log_probability", "accuracy")}
                final_runs.atomic_json(iteration / "meta.json", {"accepted": True, "candidate_idx": candidate,
                                                                  "objective_scores": details})
                final_runs.atomic_json(iteration / "val_scores.json", {str(i): values["search_score"] for i in range(256)})
                for j, row_id in enumerate(training["rollout_ids"][index]):
                    row = dict(values, example_id=row_id, scored_pair="reward", chosen_reward=margin,
                               rejected_reward=0.0, summary="A summary.")
                    (iteration / "outputs" / f"{j}.json").write_text(json.dumps(row))
                prefix = "selected" if candidate else "seed"
                search.update({f"{prefix}_objective_score": values["search_score"],
                               f"{prefix}_accuracy": values["accuracy"],
                               f"{prefix}_preference_probability": values["probability"]})
            record.update(search=search, rm_summary_instruction=incoming, metric_calls=calls)
            final_runs.atomic_json(run / f"search-{index}.json", search)
            final_runs.atomic_json(run / f"summary-rejections-{index}.json", {})
            (run / f"instruction-{index}.txt").write_text(selected + "\n")
            incoming = selected
            record["rm_train"] = {"examples": 256, "optimizer_steps": 1,
                                  "parameter_sha256": "a" * 64 if index == 0 else self.parameter_hash,
                                  "learning_rates_used": [0 if index == 0 else 9e-6],
                                  "next_learning_rate": 9e-6 if index == 0 else 0.1 * 9e-6,
                                  "global_step_before": index, "global_step_after": index + 1}
        split = {f"{kind}_source_sha256": spec["execution_inputs"]["data_sha256"][f"{kind}.jsonl"]
                 for kind in ("train", "test")}
        documents = {"status.json": {"state": "complete"}, "config.json": config, "metrics.json": metrics,
                     "rm-training.json": training,
                     "recipe.json": {"selection_source": "rollout", "selection_pair": "reward",
                                     "training_feedback_pair": "reward", "reward_training_pair": "train",
                                     "evaluation_pair": "eval",
                                     "test_evaluations": "final_round_only", "reported_checkpoint": "final_post_update"},
                     "evaluation-1.json": predictions, "test-predictions.json": predictions,
                     "execution-inputs.json": {"schema_version": 1, "source": "pinned",
                                               "rollout_sha256": spec["execution_inputs"]["rollout_sha256"],
                                               "experiment_source_sha256": {"run.py": "pinned-code"}},
                     "provenance.json": {"experiment_source_sha256": {"run.py": "pinned-code"},
                                         "reward_initial_sha256": "a" * 64},
                     "split.json": split | {"selection_source": "rollout", "evaluation_source": "official_test",
                                            "evaluation_pair": "eval",
                                            "train_ids": [row.example_id for row in self.train]}}
        for name, value in documents.items():
            final_runs.atomic_json(run / name, value)
        (run / "selected-instruction.txt").write_text(incoming + "\n")
        shutil.copytree(self.checkpoint, run / "reward-model")
        return run

    def test_prepare_invokes_only_prepare_launches_and_saves_exact_three_recipes(self):
        def preflight(command, **kwargs):
            self.assertIn("--prepare-only", command)
            self.assertTrue(kwargs["check"])
            output = Path(command[-1])
            output.mkdir()
            config = self.config(output.name, output) | {
                "prepare_only": True, "reward_arithmetic": final_runs.PLUS_REWARD_ARITHMETIC,
                "summary_extraction": "plus_full_sequence", "reward_padding_side": "tokenizer_default",
                "reflection_policy_parser": final_runs.PAPER_POLICY_PARSER, "plus_actor_postprocessing": True,
                "summary_memoization": False, "summary_cache": False,
            }
            final_runs.atomic_json(output / "config.json", config)
            return SimpleNamespace(returncode=0)
        with patch("experiment.final_runs.subprocess.run", side_effect=preflight) as run, \
                patch("experiment.final_runs.execution_inputs", return_value={
                    key: {} for key in ("experiment_source_sha256", "upstream", "launcher_sha256")}), \
                patch.object(final_runs.provenance, "freeze_batch_sources", create=True, return_value={"sha256": "s"}):
            plan = final_runs.prepare(self.batch, root=self.root)
        self.assertEqual(run.call_count, 3)
        self.assertEqual([spec["dataset"] for spec in plan["runs"]], list(final_runs.DATASETS))
        self.assertTrue(plan["preparation_complete"])
        manifest = final_runs.read(self.batch / "paper-runs.json")
        with patch.object(final_runs.provenance, "verify_batch_sources", create=True):
            self.assertEqual(final_runs.manifest_plan(self.batch / "paper-runs.json", manifest), plan)
            manifest["runs"][0]["path"] = "/a/different/completed/run"
            with self.assertRaisesRegex(ValueError, "differs from the attempts"):
                final_runs.manifest_plan(self.batch / "paper-runs.json", manifest)
        for spec in plan["runs"]:
            self.assertEqual((spec["config"]["seed"], spec["config"]["evaluation_pair"]), (42, "eval"))
            self.assertFalse(spec["config"]["prepare_only"])
            self.assertNotIn("--prepare-only", spec["attempts"][0]["command"])
            self.assertFalse(Path(spec["attempts"][0]["output"]).exists())

    def test_collect_rejects_wrong_targets_config_rounds_or_aggregates(self):
        plan = self.make_plan()
        spec = plan["runs"][0]
        run = self.complete(spec)
        result = final_runs.collect_run(spec, root=self.root)
        self.assertEqual((result["correct"], result["examples"], result["accuracy"]), (1, 2, .5))
        self.assertEqual(result["difference_pp"], -19.4)
        self.assertEqual((result["selection_source"], result["seeds"]), ("rollout", 1))
        low, high = result["accuracy_wilson95_percent"]
        self.assertTrue(0 < low < 50 < high < 100)
        mutations = {
            "config.json": lambda value: value.update(seed=43),
            "metrics.json": lambda value: value["test"].update(accuracy=1.),
            "execution-inputs.json": lambda value: value.update(source="changed"),
            "provenance.json": lambda value: value.update(experiment_source_sha256={"run.py": "changed"}),
            "split.json": lambda value: value.update(train_source_sha256="different-data"),
            "status.json": lambda value: value.update(state="running"),
            "test-predictions.json": lambda value: value[0].update(scored_pair="reward"),
        }
        for name, mutate in mutations.items():
            path = run / name
            original = final_runs.read(path)
            changed = deepcopy(original)
            mutate(changed)
            final_runs.atomic_json(path, changed)
            with self.subTest(name=name), self.assertRaises(ValueError):
                final_runs.collect_run(spec, root=self.root)
            final_runs.atomic_json(path, original)
        metrics = final_runs.read(run / "metrics.json")
        metrics["rounds"].pop()
        final_runs.atomic_json(run / "metrics.json", metrics)
        with self.assertRaisesRegex(ValueError, "missing or reordered"):
            final_runs.collect_run(spec, root=self.root)

    def test_corrupt_or_wrong_checkpoint_cannot_be_published(self):
        import torch
        from safetensors.torch import load_file, save_file
        spec = self.make_plan()["runs"][0]
        run = self.complete(spec)
        weight = run / "reward-model/model.safetensors"
        tensors = load_file(str(weight))
        key = next(iter(tensors))
        tensors[key] = torch.zeros_like(tensors[key]) + 2
        save_file(tensors, str(weight), metadata={"format": "pt"})
        with self.assertRaisesRegex(ValueError, "checkpoint parameters differ"):
            final_runs.collect_run(spec, root=self.root)
        weight.write_bytes(b"")
        with self.assertRaisesRegex(ValueError, "checkpoint cannot be loaded"):
            final_runs.collect_run(spec, root=self.root)

    def test_collect_accepts_saved_scratchpad_configs_without_requiring_the_field(self):
        spec = self.make_plan()["runs"][0]
        run = self.complete(spec)
        current = final_runs.read(run / "config.json")
        for planned_legacy, saved_legacy in ((True, False), (False, True), (True, True)):
            with self.subTest(planned_legacy=planned_legacy, saved_legacy=saved_legacy):
                planned = deepcopy(spec)
                saved = dict(current)
                if planned_legacy:
                    planned["config"]["reflection_mode"] = "scratchpad"
                if saved_legacy:
                    saved["reflection_mode"] = "scratchpad"
                final_runs.atomic_json(run / "config.json", saved)
                result = final_runs.collect_run(planned, root=self.root)
                self.assertEqual(result["accuracy"], .5)
                self.assertEqual(final_runs.read(run / "config.json"), saved)
        saved["reflection_mode"] = "direct"
        final_runs.atomic_json(run / "config.json", saved)
        with self.assertRaisesRegex(ValueError, "differs from the planned"):
            final_runs.collect_run(spec, root=self.root)

    def test_collect_requires_rollout_selection_and_one_test_evaluation(self):
        plan = self.make_plan()
        spec = plan["runs"][0]
        run = self.complete(spec)
        final_runs.collect_run(spec, root=self.root)
        selection_settings = {
            "metrics.json": lambda value: value.update(selection_source="test"),
            "split.json": lambda value: value.update(selection_source="test"),
            "recipe.json": lambda value: value.update(selection_pair="eval"),
        }
        for name, mutate in selection_settings.items():
            original = final_runs.read(run / name)
            changed = deepcopy(original)
            mutate(changed)
            final_runs.atomic_json(run / name, changed)
            with self.subTest(name=name), self.assertRaises(ValueError):
                final_runs.collect_run(spec, root=self.root)
            final_runs.atomic_json(run / name, original)
        metrics = final_runs.read(run / "metrics.json")
        early = deepcopy(metrics)
        early["rounds"][0]["evaluation"] = metrics["test"]
        final_runs.atomic_json(run / "metrics.json", early)
        with self.assertRaisesRegex(ValueError, "final scoring after the last update"):
            final_runs.collect_run(spec, root=self.root)
        final_runs.atomic_json(run / "metrics.json", metrics)
        final_runs.atomic_json(run / "evaluation-0.json", final_runs.read(run / "evaluation-1.json"))
        with self.assertRaisesRegex(ValueError, "final scoring after the last update"):
            final_runs.collect_run(spec, root=self.root)

    def test_missing_or_conflicting_selection_evidence_is_rejected(self):
        spec = self.make_plan()["runs"][0]
        run = self.complete(spec)
        mutations = [
            ("split.json", lambda v: v.pop("selection_source")),
            ("metrics.json", lambda v: v.pop("selection_source")),
            ("recipe.json", lambda v: v.pop("selection_source")),
            ("recipe.json", lambda v: v.update(selection_source="test")),
            ("recipe.json", lambda v: v.update(test_evaluations="every_round")),
            ("split.json", lambda v: v.update(evaluation_pair="reward")),
            ("split.json", lambda v: v.update(evaluation_source="training_holdout")),
            ("split.json", lambda v: v.update(test_used_for_selection=True)),
            ("recipe.json", lambda v: v.update(test_used_for_selection=True)),
            ("metrics.json", lambda v: v.update(test_used_for_selection=True)),
            ("metrics.json", lambda v: v.update(evaluation_source="training_holdout")),
            ("metrics.json", lambda v: v.update(evaluation_pair="reward")),
            ("metrics.json", lambda v: v["test"].update(used_for_selection=True)),
            ("metrics.json", lambda v: v["rounds"][-1]["evaluation"].update(selection_source="test")),
            ("metrics.json", lambda v: v["test"].update(evaluation_source="training_holdout")),
            ("recipe.json", lambda v: v.update(training_feedback_pair="eval")),
            ("recipe.json", lambda v: v.update(reward_training_pair="reward")),
        ]
        for name, mutate in mutations:
            original = final_runs.read(run / name)
            changed = deepcopy(original)
            mutate(changed)
            final_runs.atomic_json(run / name, changed)
            with self.subTest(name=name), self.assertRaises(ValueError):
                final_runs.collect_run(spec, root=self.root)
            final_runs.atomic_json(run / name, original)

    def test_report_uses_published_comparator_even_when_an_old_plan_has_stale_metadata(self):
        spec = next(s for s in self.make_plan()["runs"] if s["dataset"] == "prism")
        self.complete(spec)
        spec["plus_reference_accuracy_percent"] = 60.
        spec["plus_reference"] = {"accuracy_percent": 60., "seeds": 1}
        result = final_runs.collect_run(spec, root=self.root)
        self.assertEqual(result["plus_reference_accuracy_percent"], 62.9)
        self.assertEqual(result["difference_pp"], -12.9)
        self.assertIsNone(result["plus_reference"]["seeds"])

    def test_search_requires_full_rollout_scores_and_winning_instruction_chain(self):
        spec = self.make_plan()["runs"][0]
        run = self.complete(spec)
        mutations = [
            ("metrics.json", lambda v: v["rounds"][0].pop("search")),
            ("metrics.json", lambda v: v["rounds"][1].update(rm_summary_instruction="unrelated")),
            ("search-0.json", lambda v: v.update(selected_objective_score=0.0)),
            ("gepa-round-0/iterations/seed/val_scores.json", lambda v: v.pop("0")),
            ("gepa-round-0/iterations/seed/outputs/2.json", lambda v: v.update(example_id="test:0")),
            ("gepa-round-0/iterations/seed/outputs/2.json", lambda v: v.update(scored_pair="eval")),
            ("gepa-round-0/iterations/seed/meta.json", lambda v: v["objective_scores"].update(accuracy=1.0)),
            ("gepa-round-0/iterations/a49ce721/val_scores.json", lambda v: v.update({"2": -90.})),
            ("gepa-round-0/candidates.json", lambda v: v[1].update(summary_instructions="wrong winner")),
            ("summary-rejections-0.json", lambda v: v.update({"Compare choices in context 0.": {}})),
            ("gepa-round-1/gepa_state.json", lambda v: v.update(total_metric_calls=512)),
        ]
        for name, mutate in mutations:
            path = run / name
            original = final_runs.read(path)
            changed = deepcopy(original)
            mutate(changed)
            final_runs.atomic_json(path, changed)
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, "GEPA"):
                final_runs.collect_run(spec, root=self.root)
            final_runs.atomic_json(path, original)
        # A file-based stop writes mutually consistent output even when the
        # planned budget has not been spent.
        metrics = final_runs.read(run / "metrics.json")
        metrics["rounds"][1]["metric_calls"] = 512
        metrics["rounds"][1]["search"]["stop_reasons"] = []
        final_runs.atomic_json(run / "metrics.json", metrics)
        final_runs.atomic_json(run / "search-1.json", metrics["rounds"][1]["search"])
        final_runs.atomic_json(run / "gepa-round-1/gepa_state.json", {"total_metric_calls": 512})
        with self.assertRaisesRegex(ValueError, "GEPA"):
            final_runs.collect_run(spec, root=self.root)

    def test_rejected_instructions_can_have_a_penalty_or_an_earlier_valid_rollout(self):
        (self.directory / "outputs").mkdir()
        rows = self.train[:2]
        penalties = {"0": -11., "1": -11.}
        for index, row in enumerate(rows):
            final_runs.atomic_json(self.directory / "outputs" / f"{index}.json",
                                   dict(example_id=row.example_id, scored_pair="reward", invalid=True,
                                        selection_penalty=True, search_score=-11., chosen_reward=None, rejected_reward=None))
        self.assertIsNone(final_runs.rollout_diagnostics(self.directory, rows, penalties, rejected=True))
        with self.assertRaisesRegex(ValueError, "selection penalty"):
            final_runs.rollout_diagnostics(self.directory, rows, penalties, rejected=False)
        values = preference_scores(0., "log_probability")
        for index, row in enumerate(rows):
            final_runs.atomic_json(self.directory / "outputs" / f"{index}.json", dict(values, example_id=row.example_id,
                                   scored_pair="reward", chosen_reward=1., rejected_reward=1., summary="History."))
        measured = final_runs.rollout_diagnostics(self.directory, rows, dict.fromkeys(penalties, values["search_score"]),
                                                  rejected=True)
        self.assertEqual(measured["accuracy"], 0.)
        self.assertEqual(measured["probability"], .5)

    def test_prepare_rejects_a_mismatched_budget(self):
        directory = self.batch.with_name("batch-mismatched-budget")

        def preflight(command, **kwargs):
            output = Path(command[-1])
            output.mkdir()
            config = self.config(output.name, output) | {"prepare_only": True, "max_metric_calls": 2000}
            final_runs.atomic_json(output / "config.json", config)
            return SimpleNamespace(returncode=0)

        with patch("experiment.final_runs.subprocess.run", side_effect=preflight), \
                patch("experiment.final_runs.execution_inputs", return_value={"pinned": True}), \
                self.assertRaisesRegex(ValueError, "Unexpected final recipe"):
            final_runs.prepare(directory, root=self.root)

    def test_final_recipe_rejects_partial_data_or_changed_training_conditions(self):
        config = self.config("prism", self.batch)
        for change in ({"train_limit": 1024}, {"epochs": 2}, {"history_bundle": "expanded.json"},
                       {"test_used_for_selection": True}, {"evaluation_source": "training_holdout"},
                       {"summary_task_version": "fixed-v1"},
                       {"rollout_batch_size": 128, "max_metric_calls": 1066}, {"batch_size": 128},
                       {"summarizer": "another-model"}, {"reward_model": "another-rm"},
                       {"learning_rate": 1e-3}, {"search_objective": "probability"}, {"max_proposals": 8},
                       {"reflection_minibatch_size": 1, "max_metric_calls": 2062},
                       {"reflection_template": "custom.txt"}, {"summary_temperature": 0.0},
                       {"reflection_temperature": 0.0}, {"summary_tokens": 128}, {"reflection_tokens": 1024},
                       {"max_input_tokens": 8}, {"max_reward_tokens": 1}, {"generation_backend": "transformers"},
                       {"device": "cpu"}, {"deterministic": False}):
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, "Unexpected final recipe"):
                final_runs.validate_final_recipe(config | change, "prism")

    def test_collection_checks_actual_training_schedule_and_updates(self):
        spec = self.make_plan()["runs"][0]
        run = self.complete(spec)
        mutations = [
            ("rm-training.json", lambda v: v.update(total_pair_exposures=256)),
            ("rm-training.json", lambda v: v["rollout_ids"].reverse()),
            ("rm-training.json", lambda v: v.update(epochs_per_round=2)),
            ("rm-training.json", lambda v: v.update(schedule="constant")),
            ("metrics.json", lambda v: v["rounds"][0]["rm_train"].update(learning_rates_used=[9e-6])),
            ("metrics.json", lambda v: v["rounds"][0]["rm_train"].update(parameter_sha256="b" * 64)),
            ("metrics.json", lambda v: v["rounds"][1]["rm_train"].pop("parameter_sha256")),
            ("metrics.json", lambda v: v["rounds"][1]["rm_train"].update(parameter_sha256=v["warmup"]["parameter_sha256"])),
            ("metrics.json", lambda v: v["warmup"].update(optimizer_steps=1)),
            ("metrics.json", lambda v: v["rounds"][0]["rm_train"].update(optimizer_steps=0)),
            ("split.json", lambda v: v["train_ids"].pop()),
        ]
        for name, mutate in mutations:
            original = final_runs.read(run / name)
            changed = deepcopy(original)
            mutate(changed)
            final_runs.atomic_json(run / name, changed)
            with self.subTest(name=name), self.assertRaises(ValueError):
                final_runs.collect_run(spec, root=self.root)
            final_runs.atomic_json(run / name, original)
        # Even internally consistent shortened metrics cannot claim a full episode.
        spec["config"]["rounds"] = 1
        config = final_runs.read(run / "config.json") | {"rounds": 1}
        metrics = final_runs.read(run / "metrics.json")
        metrics["rounds"] = metrics["rounds"][:1]
        final_runs.atomic_json(run / "config.json", config)
        final_runs.atomic_json(run / "metrics.json", metrics)
        with self.assertRaisesRegex(ValueError, "released training episode"):
            final_runs.collect_run(spec, root=self.root)

    def test_wilson_interval_matches_reference_values(self):
        low, high = final_runs.wilson_interval(1401, 2000)
        self.assertAlmostEqual(100 * low, 68.006, places=2)
        self.assertAlmostEqual(100 * high, 72.017, places=2)
        self.assertAlmostEqual(final_runs.wilson_interval(0, 10)[0], 0.0, places=12)
        self.assertAlmostEqual(final_runs.wilson_interval(10, 10)[1], 1.0, places=12)

    def test_collect_accepts_empty_plus_summary_as_a_scored_generation(self):
        spec = self.make_plan()["runs"][0]
        run = self.complete(spec)
        predictions = final_runs.read(run / "evaluation-1.json")
        predictions[0]["summary"] = ""
        for name in ("evaluation-1.json", "test-predictions.json"):
            final_runs.atomic_json(run / name, predictions)
        result = final_runs.collect_run(spec, root=self.root)
        self.assertEqual((result["correct"], result["examples"], result["accuracy"]), (1, 2, .5))

    def test_execute_skips_only_verified_completed_runs(self):
        plan = self.make_plan()
        self.complete(plan["runs"][0])
        def child(command, **kwargs):
            spec = next(spec for spec in plan["runs"] if spec["dataset"] == command[1])
            self.complete(spec)
            return SimpleNamespace(returncode=0)
        with patch("experiment.final_runs.check_inputs") as check, \
                patch("experiment.final_runs.subprocess.run", side_effect=child) as run:
            result = final_runs.execute(self.batch)
        self.assertTrue(result["complete"])
        self.assertEqual(check.call_count, 2)
        self.assertEqual([call.args[0][1] for call in run.call_args_list], ["prism", "uf-p-4"])

    def test_failure_stops_later_runs_and_never_implicitly_restarts(self):
        self.make_plan()
        with patch("experiment.final_runs.check_inputs"), \
                patch("experiment.final_runs.subprocess.run", return_value=SimpleNamespace(returncode=2)) as run:
            with self.assertRaisesRegex(RuntimeError, "later datasets were not started"):
                final_runs.execute(self.batch)
            with self.assertRaisesRegex(RuntimeError, "Incomplete attempt preserved"):
                final_runs.execute(self.batch)
        self.assertEqual(run.call_count, 1)

    def test_changed_inputs_and_concurrent_execution_never_start_a_child(self):
        self.make_plan()
        with patch("experiment.final_runs.subprocess.run") as run, \
                patch("experiment.final_runs.execution_inputs", return_value={"changed": True}):
            with self.assertRaisesRegex(ValueError, "changed after preparation"):
                final_runs.execute(self.batch)
            with final_runs.batch_lock(self.batch), self.assertRaisesRegex(RuntimeError, "already executing"):
                final_runs.execute(self.batch)
        run.assert_not_called()

    def test_gpu_probe_uses_the_worker_reservation_and_requires_native_bf16(self):
        from experiment.vllm_worker import cuda_capacity_error

        gib = 2**30
        with patch("torch.cuda.is_available", return_value=True) as available, \
                patch("torch.cuda.is_bf16_supported", return_value=True) as bf16, \
                patch("torch.cuda.mem_get_info", return_value=(9 * gib, 20 * gib)) as memory:
            self.assertIsNone(cuda_capacity_error(.45))
            bf16.assert_called_with(including_emulation=False)
            memory.return_value = (8 * gib, 20 * gib)
            self.assertIn("9.00 GiB free", cuda_capacity_error(.45))
            bf16.return_value = False
            self.assertIn("BF16", cuda_capacity_error(.45))
            available.return_value = False
            self.assertIn("unavailable", cuda_capacity_error(.45))

    def test_busy_gpu_preserves_the_unstarted_plan_for_retry(self):
        plan = self.make_plan()
        spec = plan["runs"][0]
        original = (self.batch / "plan.json").read_bytes()
        with patch("experiment.final_runs.execution_inputs", return_value=spec["execution_inputs"]), \
                patch("experiment.final_runs.subprocess.run", return_value=SimpleNamespace(
                    returncode=1, stderr="Insufficient free memory")) as launch:
            with self.assertRaisesRegex(RuntimeError, "Insufficient free memory"):
                final_runs.execute(self.batch)
            launch.assert_called_once()
            command = launch.call_args.args[0]
            self.assertEqual(command[0], str(self.root / ".venv-vllm/bin/python"))
            self.assertEqual(command[-1], "0.45")
            self.assertEqual(launch.call_args.kwargs["cwd"], self.root)
        self.assertEqual((self.batch / "plan.json").read_bytes(), original)
        self.assertFalse(Path(spec["attempts"][0]["output"]).exists())

    def test_existing_incomplete_or_invalid_attempt_never_launches_or_changes_artifacts(self):
        plan = self.make_plan()
        spec = plan["runs"][0]
        run = Path(spec["attempts"][0]["output"])
        run.mkdir()
        (run / "run.log").write_text("original interrupted training\n")
        original_plan = (self.batch / "plan.json").read_bytes()
        with patch("experiment.final_runs.subprocess.run") as child:
            for state in ("failed", "running", "complete"):
                final_runs.atomic_json(run / "status.json", {"state": state})
                with self.subTest(state=state), self.assertRaisesRegex(RuntimeError, "preserved"):
                    final_runs.execute(self.batch)
            child.assert_not_called()
        self.assertEqual((run / "run.log").read_text(), "original interrupted training\n")
        self.assertEqual((self.batch / "plan.json").read_bytes(), original_plan)
        self.assertEqual(list(run.parent.iterdir()), [run])

    def test_final_launchers_keep_the_builtin_reflection_prompts(self):
        # UF-P2 and UF-P4 share PRISM's reflection meta-prompt and system prompt.
        launchers = {launcher for launcher, _ in final_runs.DATASETS.values()} | {"run-experiment.sh"}
        for launcher in sorted(launchers):
            text = (final_runs.ROOT / "scripts" / launcher).read_text()
            with self.subTest(launcher=launcher):
                self.assertNotIn("--reflection-template", text)
                self.assertNotIn("--reflection-system", text)

    def test_report_incomplete_runs_without_inference_or_claiming_completion(self):
        plan = self.make_plan()
        self.complete(plan["runs"][0])
        with patch("experiment.final_runs.subprocess.run", side_effect=AssertionError("No process may start")):
            result = final_runs.report(self.batch)
        self.assertFalse(result["complete"])
        self.assertEqual([row["status"] for row in result["results"]], ["complete", "unverified", "unverified"])


if __name__ == "__main__":
    unittest.main()
