from copy import deepcopy
import json
import math
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from experiment.batch import (
    BatchError, METHODS, SEEDS, aggregate, compare_matched, compare_repeatability, completed_run,
    execute_plan, main, make_plan, run_command, write_json,
)
from experiment.reflection import final_policy_block


def record_for(spec):
    config = deepcopy(spec["config"])
    seed, method = config["seed"], config["method"]
    train_count, validation_count = config["train_limit"], config["validation_limit"]
    phase = {"examples": train_count * config["epochs"],
             "optimizer_steps": math.ceil(train_count / config["batch_size"]) * config["epochs"],
             "loss": 0.6, "accuracy": 0.5, "parameter_sha256": f"{seed + 1:064x}"}
    warmup_epochs = config.get("warmup_epochs", config["epochs"])
    warmup = dict(phase, examples=train_count * warmup_epochs,
                  optimizer_steps=math.ceil(train_count / config["batch_size"]) * warmup_epochs)
    if warmup_epochs == 0:
        warmup.update(loss=None, accuracy=None, parameter_sha256=f"{seed:064x}")
    split = {"train_ids": [f"uf-p-2/train/{i}" for i in range(train_count)],
             "validation_ids": [f"uf-p-2/train/{10000 + i}" for i in range(validation_count)],
             "train_source_sha256": "train-hash", "test_source_sha256": "test-hash", "selection_source": "validation"}
    predictions = []
    for identity in split["validation_ids"]:
        margin = 1.0 if len(predictions) % 2 == 0 else -1.0
        predictions.append({"example_id": identity, "summary": "preferences" if method != "none" else "",
                            "chosen_reward": margin, "rejected_reward": 0.0, "margin": margin,
                            "accuracy": float(margin > 0), "probability": 1 / (1 + math.exp(-margin))})
    final = {"examples": validation_count, "accuracy": 0.5, "mean_preference_probability": 0.5}
    if "search_objective" in config:
        for prediction in predictions:
            logp = math.log(prediction["probability"])
            prediction.update(log_probability=logp, search_objective=config["search_objective"],
                              search_score=max(-10.0, logp) if config["search_objective"] == "log_probability"
                              else prediction["probability"])
        final.update(search_objective=config["search_objective"],
                     mean_log_preference_probability=sum(p["log_probability"] for p in predictions) / validation_count,
                     mean_objective_score=sum(p["search_score"] for p in predictions) / validation_count)
    rounds = [{"round": index, "rm_train": deepcopy(phase), "validation": deepcopy(final)} for index in range(config["rounds"])]
    if method == "gepa":
        for row in rounds:
            row["metric_calls"] = config["max_metric_calls"] + 2
            row["search"] = {"valid_proposals": 1, "invalid_proposals": 0}
    return {
        "name": spec["name"], "config": config, "split": split,
        "provenance": {"reward_initial_sha256": f"{seed:064x}",
                       "models": {"reward_revision": "reward-rev", "summarizer_revision": "summary-rev"}},
        "metrics": {"warmup": warmup, "rounds": rounds, "elapsed_seconds": 12.0},
        "predictions": [deepcopy(predictions) for _ in rounds],
        "quality": {"reflection_calls": 1 if method == "gepa" else 0, "instruction_changed": method == "gepa"},
        "prompt0_text": Path(config["prompt0"]).read_text().strip() if config.get("prompt0") else None,
    }


def save_record(record):
    path = Path(record["config"]["output"])
    path.mkdir(parents=True)
    write_json(path / "status.json", {"state": "complete"})
    for key in ("config", "split", "provenance", "metrics"):
        write_json(path / f"{key}.json", record[key])
    for index, values in enumerate(record["predictions"]):
        write_json(path / f"validation-{index}.json", values)
    events = []
    for _ in record["metrics"]["rounds"]:
        events.append({"generation_kind": "reflection", "generated_tokens": 20,
                       "ended_with_eos": True, "output_capped": False})
        size = record["config"].get("reflection_minibatch_size", 1)
        events.append({"stage": "reflection.feedback", "examples": size,
                       "example_ids": record["split"]["train_ids"][:size]})
    (path / "events.jsonl").write_text("".join(json.dumps(row) + "\n" for row in events))
    instruction = record.get("prompt0_text") or "instructions"
    (path / "selected-instruction.txt").write_text(instruction + "\n")
    (path / "seed-instruction.txt").write_text(instruction + "\n")
    (path / "reward-model").mkdir()
    (path / "reward-model/config.json").write_text("{}")
    (path / "reward-model/model.safetensors").write_bytes(b"fixture")


class BatchTests(unittest.TestCase):
    def test_saved_optional_prompt_settings_round_trip_through_training_cli(self):
        from experiment.run import main as train_main

        config = make_plan(Path("/tmp/unused-batch"))["runs"][-1]["config"]
        config.update(prompt0=None, history_bundle=None, reflection_template=None, prepare_only=False,
                      reflection_system="/saved-prompt.txt", reflection_system_sha256="f" * 64)
        with patch("sys.argv", ["run", *run_command(config)[3:]]), patch("experiment.run.run") as train:
            train_main()
        args = train.call_args.args[0]
        self.assertIsNone(args.prompt0)
        self.assertIsNone(args.history_bundle)
        self.assertIsNone(args.reflection_template)
        self.assertFalse(args.prepare_only)
        self.assertEqual((args.reflection_system, args.reflection_system_sha256),
                         (config["reflection_system"], config["reflection_system_sha256"]))

    def test_development_launcher_rejects_saved_paper_plans_before_starting_children(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            plan = make_plan(root)
            # A saved paper configuration with missing historical defaults must
            # never acquire the current CLI's selection/evaluation defaults.
            plan["runs"][-1]["config"].update(protocol="plus-paper", evaluate_test=False)
            with self.assertRaisesRegex(ValueError, "cannot execute plus-paper"):
                run_command(plan["runs"][-1]["config"])
            launched = []
            with self.assertRaisesRegex(BatchError, "cannot execute plus-paper"):
                execute_plan(plan, root, launch=lambda *args, **kwargs: launched.append(args))
            self.assertEqual(launched, [])
            self.assertFalse((root / "batch-status.json").exists())

    def test_rm_recipe_is_shared_by_all_methods_and_gates_have_real_warmup_updates(self):
        for settings, batch_size, schedule in (({}, 128, "plus"),
                                               ({"batch_size": 8, "rm_scheduler": "constant"}, 8, "constant")):
            with self.subTest(settings=settings):
                plan = make_plan(Path("/tmp/unused-batch"), **settings)
                for spec in plan["runs"]:
                    config = spec["config"]
                    self.assertEqual(config["batch_size"], batch_size)
                    self.assertEqual(config["rm_scheduler"], schedule)
                    self.assertEqual(config["search_objective"], "log_probability")
                    self.assertEqual(config["epochs"], 1)
                    self.assertNotIn("warmup_epochs", config)
                    command = run_command(config)
                    self.assertEqual(command[command.index("--batch-size") + 1], str(batch_size))
                    self.assertEqual(command[command.index("--rm-scheduler") + 1], schedule)
                    self.assertEqual(command[command.index("--search-objective") + 1], "log_probability")
                    if spec["stage"] == "measurement":
                        self.assertEqual((config["train_limit"], config["validation_limit"], config["rounds"]),
                                         (1024, 256, 2))
                    else:
                        self.assertEqual(config["train_limit"], max(32, 2 * batch_size))
                        phase_steps = math.ceil(config["train_limit"] / batch_size)
                        self.assertGreaterEqual(phase_steps, 2)
                        self.assertGreater(phase_steps, math.ceil(0.03 * 2 * phase_steps))
                compare_matched([record_for(plan["runs"][0]), record_for(plan["runs"][2])])

    def test_rm_plan_settings_are_validated_and_cli_overrides_apply_to_every_method(self):
        for batch_size in (0, -1, True, 1.5, "128", None):
            with self.subTest(batch_size=batch_size), self.assertRaisesRegex(ValueError, "positive integer"):
                make_plan(Path("/tmp/unused-batch"), batch_size=batch_size)
        with self.assertRaisesRegex(ValueError, "rm_scheduler"):
            make_plan(Path("/tmp/unused-batch"), rm_scheduler="restart")
        for arguments in (("--execute", "/tmp/unused-batch", "--batch-size", "128"),
                          ("--execute", "/tmp/unused-batch", "--rm-scheduler", "plus"),
                          ("--plan-only", "--batch-size", "0")):
            with self.subTest(arguments=arguments), patch("sys.argv", ["batch", *arguments]):
                with self.assertRaises(SystemExit) as error:
                    main()
                self.assertEqual(error.exception.code, 2)
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "batch"
            with patch("sys.argv", ["batch", "--output", str(output), "--plan-only",
                                    "--batch-size", "64", "--rm-scheduler", "constant"]):
                main()
            saved = json.loads((output / "plan.json").read_text())
            self.assertEqual({(spec["config"]["batch_size"], spec["config"]["rm_scheduler"])
                              for spec in saved["runs"]}, {(64, "constant")})

    def test_new_plans_use_explicit_reflection_budgets_without_mode(self):
        for override, expected in ((None, 2048), (4096, 4096)):
            with self.subTest(override=override):
                plan = make_plan(Path("/tmp/unused-batch"), reflection_tokens=override)
                for spec in plan["runs"]:
                    config = spec["config"]
                    self.assertNotIn("reflection_mode", config)
                    self.assertEqual(config["reflection_tokens"], expected)
                    command = run_command(config)
                    self.assertNotIn("--reflection-mode", command)
                    self.assertEqual(command[command.index("--reflection-tokens") + 1], str(expected))
        default = make_plan(Path("/tmp/unused-batch"))["runs"][0]["config"]
        self.assertEqual(default["reflection_tokens"], 2048)
        self.assertEqual(default["reflection_minibatch_size"], 1)
        with self.assertRaisesRegex(ValueError, "positive integer"):
            make_plan(Path("/tmp/unused-batch"), reflection_tokens=0)

    def test_two_example_plan_is_saved_and_executed_with_explicit_setting(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            plan = make_plan(output, reflection_minibatch_size=2)
            write_json(output / "plan.json", plan)
            plan = json.loads((output / "plan.json").read_text())
            for spec in plan["runs"][:-1]:
                save_record(record_for(spec))
            launched = []

            def launch(command, **kwargs):
                self.assertEqual(command[command.index("--reflection-minibatch-size") + 1], "2")
                child_output = command[command.index("--output") + 1]
                spec = next(row for row in plan["runs"] if row["config"]["output"] == child_output)
                self.assertEqual(spec["config"]["reflection_minibatch_size"], 2)
                save_record(record_for(spec))
                launched.append(spec["name"])

            execute_plan(plan, output, launch=launch)
            self.assertEqual(launched, [spec["name"] for spec in plan["runs"][-1:]])
            self.assertEqual(json.loads((output / "plan.json").read_text()), plan)

    def test_minibatch_validates_type_data_and_metric_budget(self):
        for size in (0, -1, True, 1.5, "2", None):
            with self.subTest(size=size), self.assertRaisesRegex(ValueError, "positive integer"):
                make_plan(Path("/tmp/unused-batch"), reflection_minibatch_size=size)
        with self.assertRaisesRegex(ValueError, "training limit"):
            make_plan(Path("/tmp/unused-batch"), train_limit=1, reflection_minibatch_size=2)
        with self.assertRaisesRegex(ValueError, "Metric budget"):
            make_plan(Path("/tmp/unused-batch"), max_metric_calls=130, reflection_minibatch_size=2)
        plan = make_plan(Path("/tmp/unused-batch"), validation_limit=64, max_metric_calls=132, reflection_minibatch_size=2)
        self.assertEqual(plan["runs"][2]["config"]["max_metric_calls"], 32)
        larger = make_plan(Path("/tmp/unused-batch"), reflection_minibatch_size=40)
        self.assertEqual({row["config"]["train_limit"] for row in larger["runs"][:3]}, {256})
        self.assertEqual(larger["runs"][2]["config"]["max_metric_calls"], 96)
        compare_matched([record_for(larger["runs"][0]), record_for(larger["runs"][2])])
        larger_minibatch = make_plan(Path("/tmp/unused-batch"), batch_size=8, reflection_minibatch_size=40)
        self.assertEqual({row["config"]["train_limit"] for row in larger_minibatch["runs"][:3]}, {40})

    def test_legacy_minibatch_matches_one_and_rejects_two(self):
        records = [record_for(spec) for spec in make_plan(Path("/tmp/unused-batch"))["runs"][:2]]
        del records[0]["config"]["reflection_minibatch_size"]
        compare_matched(records)
        compare_matched(list(reversed(records)))
        records[1]["config"]["reflection_minibatch_size"] = 2
        for ordered in (records, list(reversed(records))):
            with self.assertRaisesRegex(BatchError, "reflection_minibatch_size"):
                compare_matched(ordered)

    def test_legacy_rm_settings_match_explicit_defaults_and_reject_changes_symmetrically(self):
        plan = make_plan(Path("/tmp/unused-batch"), rm_scheduler="constant")
        for spec in plan["runs"][:2]:
            spec["config"]["epochs"] = 2  # Omitted warmup follows epochs, not a hardcoded one.
            del spec["config"]["rm_scheduler"]
        records = [record_for(spec) for spec in plan["runs"][:2]]
        records[1]["config"].update(rm_scheduler="constant", warmup_epochs=2)
        original = deepcopy(records)
        for ordered in (records, list(reversed(records))):
            compare_matched(ordered)
        self.assertEqual(records, original)
        for key, value in (("rm_scheduler", "plus"), ("warmup_epochs", 0), ("warmup_epochs", 1)):
            changed = deepcopy(records)
            changed[1]["config"][key] = value
            for ordered in (changed, list(reversed(changed))):
                with self.subTest(key=key, value=value, first=ordered[0]["name"]):
                    with self.assertRaisesRegex(BatchError, key):
                        compare_matched(ordered)

    def test_completed_rm_settings_resolve_defaults_and_reject_mismatches_both_directions(self):
        for key, default, changed in (("rm_scheduler", "constant", "plus"), ("warmup_epochs", 2, 0)):
            for explicit_in_spec in (False, True):
                with self.subTest(key=key, explicit_in_spec=explicit_in_spec), tempfile.TemporaryDirectory() as directory:
                    spec = make_plan(Path(directory))["runs"][0]
                    spec["config"]["epochs"] = 2
                    spec["config"].pop(key, None)
                    record = record_for(spec)
                    explicit = spec["config"] if explicit_in_spec else record["config"]
                    explicit[key] = default
                    save_record(record)
                    completed_run(spec)
                    explicit[key] = changed
                    write_json(Path(record["config"]["output"]) / "config.json", record["config"])
                    with self.assertRaisesRegex(BatchError, key):
                        completed_run(spec)

    def test_completed_run_accounts_for_distinct_warmup_epochs_including_zero(self):
        for warmup_epochs in (0, 1, 3):
            with self.subTest(warmup_epochs=warmup_epochs), tempfile.TemporaryDirectory() as directory:
                spec = make_plan(Path(directory))["runs"][0]
                spec["config"].update(epochs=2, warmup_epochs=warmup_epochs, rm_scheduler="plus")
                record = record_for(spec)
                save_record(record)
                completed_run(spec)
                original = deepcopy(record["metrics"])
                path = Path(record["config"]["output"])
                for field, error in (("examples", "example budget"), ("optimizer_steps", "update budget")):
                    changed = deepcopy(original)
                    changed["warmup"][field] += 1
                    write_json(path / "metrics.json", changed)
                    with self.assertRaisesRegex(BatchError, error):
                        completed_run(spec)
                if warmup_epochs == 0:
                    changed = deepcopy(original)
                    changed["warmup"]["parameter_sha256"] = "0" * 64
                    write_json(path / "metrics.json", changed)
                    with self.assertRaisesRegex(BatchError, "warmup hash"):
                        completed_run(spec)

    def test_full_data_limits_use_actual_split_counts_for_rm_budgets(self):
        with tempfile.TemporaryDirectory() as directory:
            spec = make_plan(Path(directory))["runs"][0]
            spec["config"].update(epochs=2, warmup_epochs=0)
            record = record_for(spec)
            for config in (spec["config"], record["config"]):
                config.update(train_limit=0, validation_limit=0)
            save_record(record)
            completed_run(spec)
            record["metrics"]["rounds"][0]["rm_train"]["optimizer_steps"] = 0
            write_json(Path(record["config"]["output"]) / "metrics.json", record["metrics"])
            with self.assertRaisesRegex(BatchError, "update budget"):
                completed_run(spec)

    def test_completed_minibatch_mismatch_is_rejected_in_both_directions(self):
        with tempfile.TemporaryDirectory() as directory:
            spec = make_plan(Path(directory))["runs"][0]
            record = record_for(spec)
            del record["config"]["reflection_minibatch_size"]
            save_record(record)
            completed_run(spec)  # Legacy omission is an explicit size-one match.
            spec["config"]["reflection_minibatch_size"] = 2
            with self.assertRaisesRegex(BatchError, "reflection_minibatch_size"):
                completed_run(spec)
            del spec["config"]["reflection_minibatch_size"]
            record["config"]["reflection_minibatch_size"] = 2
            write_json(Path(record["config"]["output"]) / "config.json", record["config"])
            with self.assertRaisesRegex(BatchError, "reflection_minibatch_size"):
                completed_run(spec)

    def test_cli_cannot_override_saved_minibatch_or_use_invalid_budget(self):
        for arguments in (("--execute", "/tmp/unused-batch", "--reflection-minibatch-size", "2"),
                          ("--plan-only", "--reflection-minibatch-size", "0"),
                          ("--plan-only", "--train-limit", "1", "--reflection-minibatch-size", "2"),
                          ("--plan-only", "--max-metric-calls", "130", "--reflection-minibatch-size", "2")):
            with self.subTest(arguments=arguments), patch("sys.argv", ["batch", *arguments]):
                with self.assertRaises(SystemExit) as error:
                    main()
                self.assertEqual(error.exception.code, 2)

    def test_legacy_scratchpad_records_match_current_configs_but_not_direct(self):
        records = [record_for(spec) for spec in make_plan(Path("/tmp/unused-batch"))["runs"][:2]]
        records[1]["config"]["reflection_mode"] = "scratchpad"
        compare_matched(records)
        compare_matched(list(reversed(records)))
        records[1]["config"]["reflection_mode"] = "direct"
        for ordered in (records, list(reversed(records))):
            with self.assertRaisesRegex(BatchError, "reflection_mode"):
                compare_matched(ordered)

    def test_legacy_scratchpad_commands_omit_removed_mode_and_direct_is_rejected(self):
        config = make_plan(Path("/tmp/unused-batch"))["runs"][0]["config"]
        command = run_command(config)
        config["reflection_mode"] = "scratchpad"
        self.assertEqual(run_command(config), command)
        config["reflection_mode"] = "direct"
        with self.assertRaisesRegex(BatchError, "Direct/no-CoT"):
            run_command(config)

    def test_completed_scratchpad_configs_match_current_configs_in_both_directions(self):
        for saved_mode, planned_mode in (("scratchpad", None), (None, "scratchpad")):
            with self.subTest(saved=saved_mode, planned=planned_mode), tempfile.TemporaryDirectory() as directory:
                spec = make_plan(Path(directory))["runs"][0]
                record = record_for(spec)
                if saved_mode:
                    record["config"]["reflection_mode"] = saved_mode
                if planned_mode:
                    spec["config"]["reflection_mode"] = planned_mode
                save_record(record)
                completed_run(spec)
                record["config"]["reflection_mode"] = "direct"
                write_json(Path(record["config"]["output"]) / "config.json", record["config"])
                with self.assertRaisesRegex(BatchError, "reflection_mode"):
                    completed_run(spec)

    def test_direct_execution_is_rejected_without_changing_saved_attempts(self):
        for pending_index in (-1, 0):
            with self.subTest(pending=pending_index), tempfile.TemporaryDirectory() as directory:
                output = Path(directory)
                plan = make_plan(output)
                for spec in plan["runs"]:
                    spec["config"]["reflection_mode"] = "direct"
                pending_spec = plan["runs"][pending_index]
                for spec in plan["runs"]:
                    if spec is not pending_spec:
                        save_record(record_for(spec))
                pending = Path(pending_spec["config"]["output"])
                pending.mkdir()
                (pending / "run.log").write_text("original attempt")
                write_json(output / "batch-status.json", {"state": "failed"})
                original = deepcopy(plan)
                with self.assertRaisesRegex(BatchError, "Direct/no-CoT"), patch("experiment.batch.subprocess.run") as launch:
                    execute_plan(plan, output, launch=launch)
                launch.assert_not_called()
                self.assertEqual(plan, original)
                self.assertEqual((pending / "run.log").read_text(), "original attempt")
                self.assertEqual(json.loads((output / "batch-status.json").read_text()), {"state": "failed"})
                self.assertFalse((output / "failed-attempts").exists())

    def test_completed_legacy_comparison_remains_readable(self):
        for legacy_mode in ("direct", "scratchpad"):
            with self.subTest(mode=legacy_mode), tempfile.TemporaryDirectory() as directory:
                output = Path(directory)
                plan = make_plan(output, methods=("none", "fixed", "gepa"), seeds=(42, 43, 44))
                for spec in plan["runs"]:
                    spec["config"]["reflection_mode"] = legacy_mode
                    save_record(record_for(spec))
                with patch("experiment.batch.subprocess.run") as launch:
                    execute_plan(plan, output, launch=launch)
                launch.assert_not_called()
                results = json.loads((output / "results.json").read_text())
                self.assertEqual(len(results["runs"]), 9)

    def test_custom_prompt_is_snapshotted_and_shared_by_all_conditions(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "custom prompt.txt"
            source.write_text("  Compare chosen and rejected answers.\nKeep supported preferences.\n", encoding="utf-8")
            output = root / "batch"
            plan = make_plan(output, prompt0=source)
            snapshot = output / "prompt0.txt"
            self.assertEqual(plan["prompt0_text"], "Compare chosen and rejected answers.\nKeep supported preferences.")
            self.assertEqual(snapshot.read_text().strip(), plan["prompt0_text"])
            for spec in plan["runs"]:
                self.assertEqual(spec["config"]["prompt0"], str(snapshot))
                command = run_command(spec["config"])
                self.assertEqual(command[command.index("--prompt0") + 1], str(snapshot))
            source.write_text("Edited after the plan was created.")
            self.assertEqual(snapshot.read_text().strip(), plan["prompt0_text"])
            records = [record_for(spec) for spec in plan["runs"][3:]]
            compare_matched(records)
            records[-1]["prompt0_text"] = "different instruction"
            with self.assertRaisesRegex(BatchError, "initial prompt0"):
                compare_matched(records)

    def test_missing_empty_prompt_and_wrong_saved_prompt_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "prompt.txt"
            with self.assertRaises(ValueError):
                make_plan(root / "missing", prompt0=source)
            source.write_text(" \n\t")
            with self.assertRaises(ValueError):
                make_plan(root / "empty", prompt0=source)
            source.write_text("Use historical preference contrasts.")
            plan = make_plan(root / "batch", prompt0=source)
            spec = plan["runs"][0]
            save_record(record_for(spec))
            completed_run(spec)
            (Path(spec["config"]["output"]) / "seed-instruction.txt").write_text("Dataset default instead of custom prompt")
            with self.assertRaisesRegex(BatchError, "initial prompt differs"):
                completed_run(spec)

    def test_execution_uses_saved_prompt_without_original_source(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "prompt.txt"
            source.write_text("Compare choices; preserve differences between users.")
            output = root / "batch"
            plan = make_plan(output, prompt0=source)
            for spec in plan["runs"][:-1]:
                save_record(record_for(spec))
            source.unlink()
            (output / "prompt0.txt").unlink()
            launched = []

            def launch(command, **kwargs):
                child_output = command[command.index("--output") + 1]
                spec = next(row for row in plan["runs"] if row["config"]["output"] == child_output)
                launched.append(spec["name"])
                save_record(record_for(spec))

            execute_plan(plan, output, launch=launch)
            self.assertEqual((output / "prompt0.txt").read_text().strip(), plan["prompt0_text"])
            self.assertEqual(launched, [row["name"] for row in plan["runs"][-1:]])
            self.assertEqual(json.loads((output / "batch-status.json").read_text())["state"], "complete")

    def test_edited_batch_prompt_does_not_mix_initial_instructions(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "prompt.txt"
            source.write_text("Initial instruction.")
            output = root / "batch"
            plan = make_plan(output, prompt0=source)
            (output / "prompt0.txt").write_text("Different instruction.")
            launched = []
            with self.assertRaisesRegex(BatchError, "differs from the saved plan"):
                execute_plan(plan, output, launch=lambda command, **kwargs: launched.append(command))
            self.assertFalse(launched)

    def test_plan_is_validation_only_and_matches_data_across_seeds(self):
        plan = make_plan(Path("/tmp/unused-batch"))
        self.assertEqual(len(plan["runs"]), 5)
        self.assertEqual([row["stage"] for row in plan["runs"][:3]], ["repeatability", "repeatability", "gepa-validity"])
        main = plan["runs"][3:]
        self.assertEqual({(row["config"]["method"], row["config"]["seed"]) for row in main}, {(m, s) for m in METHODS for s in SEEDS})
        for spec in plan["runs"]:
            config = spec["config"]
            self.assertEqual(config["split_seed"], 42)
            self.assertTrue(config["deterministic"])
            command = run_command(config)
            self.assertIn("--deterministic", command)
            self.assertNotIn("--evaluate-test", command)
            if spec["stage"] == "measurement":
                self.assertEqual((config["train_limit"], config["validation_limit"], config["rounds"]), (1024, 256, 2))

    def test_single_seed_summary_and_optional_control(self):
        plan = make_plan(Path("/tmp/unused-batch"))
        result = aggregate([record_for(spec) for spec in plan["runs"][3:]])
        self.assertEqual(len(result["runs"]), 2)
        self.assertIsNone(result["paired_delta_sample_sd_pp"])
        self.assertIsNone(result["summary"]["gepa"]["sample_sd_accuracy"])
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "batch"
            with patch("sys.argv", ["batch", "--output", str(output), "--plan-only",
                                    "--seeds", "43", "44", "--methods", "none", "fixed", "gepa"]):
                main()
            plan = json.loads((output / "plan.json").read_text())
            self.assertEqual(plan["methods"], ["none", "fixed", "gepa"])
            self.assertEqual(plan["seeds"], [43, 44])
            self.assertEqual(len(plan["runs"]), 9)
        for settings in ({"methods": ("fixed",)}, {"methods": ("fixed", "gepa", "gepa")},
                         {"seeds": ()}, {"seeds": (42, 42)}, {"seeds": (-1,)}, {"seeds": (2**32,)},
                         {"seeds": (True,)}):
            with self.subTest(settings=settings), self.assertRaises(ValueError):
                make_plan(Path("/tmp/unused-batch"), **settings)

    def test_unhealthy_cot_gate_prevents_measurements(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            plan = make_plan(output)
            launched = []

            def launch(command, **kwargs):
                spec = next(row for row in plan["runs"]
                            if row["config"]["output"] == command[command.index("--output") + 1])
                record = record_for(spec)
                if spec["stage"] == "gepa-validity":
                    record["metrics"]["rounds"][0]["search"].update(valid_proposals=0, invalid_proposals=1)
                save_record(record)
                launched.append(spec["name"])

            with self.assertRaisesRegex(ValueError, "no valid proposals"):
                execute_plan(plan, output, launch=launch)
            self.assertEqual(launched, ["gate-fixed-a", "gate-fixed-b", "gate-gepa"])
            self.assertFalse((output / "results.json").exists())

    def test_completed_artifacts_and_failures_are_validated(self):
        with tempfile.TemporaryDirectory() as directory:
            spec = make_plan(Path(directory))["runs"][0]
            record = record_for(spec)
            save_record(record)
            result = completed_run(spec)
            self.assertEqual(result["metrics"], record["metrics"])
            path = Path(spec["config"]["output"])
            write_json(path / "status.json", {"state": "failed"})
            with self.assertRaisesRegex(BatchError, "not complete"):
                completed_run(spec)
            write_json(path / "status.json", {"state": "complete"})
            (path / "test-predictions.json").write_text("[]")
            with self.assertRaisesRegex(BatchError, "test scoring"):
                completed_run(spec)

    def test_gepa_gate_rejects_no_real_or_truncated_reflection(self):
        with tempfile.TemporaryDirectory() as directory:
            spec = make_plan(Path(directory))["runs"][2]
            save_record(record_for(spec))
            path = Path(spec["config"]["output"])
            (path / "events.jsonl").write_text("")
            with self.assertRaisesRegex(BatchError, "without a real reflection"):
                completed_run(spec)
            (path / "events.jsonl").write_text(json.dumps({"generation_kind": "reflection", "generated_tokens": 1024,
                                                        "ended_with_eos": False, "output_capped": True}) + "\n")
            with self.assertRaisesRegex(BatchError, "truncated reflection"):
                completed_run(spec)

    def test_measurement_accepts_capped_reflections_exactly_as_the_runtime_does(self):
        with tempfile.TemporaryDirectory() as directory:
            spec = next(row for row in make_plan(Path(directory))["runs"] if row["name"] == "gepa-42")
            save_record(record_for(spec))
            path = Path(spec["config"]["output"]) / "events.jsonl"
            original = path.read_text()
            # FrozenLM keeps a capped reflection only if a complete fenced policy precedes the cap.
            complete = "Reasoning.\nFinal policy:\n```\nPrefer concise answers.\n```\nThis works because the"
            truncated = "Reasoning.\nFinal policy:\n```\nPrefer concise"
            self.assertIsNotNone(final_policy_block(complete, require_fence=True))
            self.assertIsNone(final_policy_block(truncated, require_fence=True))
            capped = {"generation_kind": "reflection", "generated_tokens": 2048,
                      "ended_with_eos": False, "output_capped": True}
            skipped = {"stage": "reflection.parse", "valid": False, "reason": "output_capped"}
            extracted = {"stage": "reflection.parse", "valid": True}

            def write(raw, outcome):
                rows = ([] if raw is None else [{"stage": "reflection.output", "raw_output": raw}]) + [capped, outcome]
                path.write_text(original + "".join(json.dumps(row) + "\n" for row in rows))

            for raw, outcome in ((truncated, skipped), (complete, extracted)):
                with self.subTest(accepted=outcome):
                    write(raw, outcome)
                    self.assertEqual(completed_run(spec)["quality"]["reflection_output_caps"], 1)
            for raw, outcome in ((truncated, {}), (truncated, extracted), (None, extracted),
                                 (complete, {**skipped, "reason": "other"}), (complete, {**extracted, "stage": "other"})):
                with self.subTest(raw=raw, rejection=outcome):
                    write(raw, outcome)
                    with self.assertRaisesRegex(BatchError, "neither discarded nor accepted"):
                        completed_run(spec)

    def test_repeatability_checks_phase_hashes_and_predictions(self):
        plan = make_plan(Path("/tmp/unused-batch"))
        first, second = [record_for(row) for row in plan["runs"][:2]]
        compare_repeatability(first, second)
        second["metrics"]["rounds"][0]["rm_train"]["parameter_sha256"] = "0" * 64
        with self.assertRaisesRegex(BatchError, "repeatability"):
            compare_repeatability(first, second)
        second = record_for(plan["runs"][1])
        second["predictions"][0][0]["summary"] = "different"
        with self.assertRaisesRegex(BatchError, "predictions"):
            compare_repeatability(first, second)

    def test_repeatability_accepts_new_diagnostics_for_legacy_constant_runs_without_ignoring_changes(self):
        plan = make_plan(Path("/tmp/unused-batch"), batch_size=8, rm_scheduler="constant")
        legacy, modern = [record_for(row) for row in plan["runs"][:2]]
        del legacy["config"]["rm_scheduler"]
        modern["config"].update(rm_scheduler="constant", warmup_epochs=modern["config"]["epochs"])
        global_step = 0
        for phase in [modern["metrics"]["warmup"]] + [row["rm_train"] for row in modern["metrics"]["rounds"]]:
            steps = phase["optimizer_steps"]
            phase.update(global_step_before=global_step, global_step_after=global_step + steps,
                         learning_rates_used=[modern["config"]["learning_rate"]] * steps,
                         next_learning_rate=modern["config"]["learning_rate"])
            global_step += steps
        originals = deepcopy((legacy, modern))
        compare_repeatability(legacy, modern)
        compare_repeatability(modern, legacy)
        self.assertEqual((legacy, modern), originals)
        for key, value in (("global_step_before", 999), ("global_step_after", 999),
                           ("learning_rates_used", [0.0] * 4), ("next_learning_rate", 0.0)):
            changed = deepcopy(modern)
            changed["metrics"]["rounds"][0]["rm_train"][key] = value
            with self.subTest(key=key), self.assertRaisesRegex(BatchError, "repeatability"):
                compare_repeatability(legacy, changed)

    def test_vllm_runtime_seed_is_matched_to_its_own_run(self):
        plan = make_plan(Path("/tmp/unused-batch"), seeds=(42, 43), generation={"generation_backend": "vllm"})
        rows = [record_for(spec) for spec in plan["runs"][3:]]
        for row in rows:
            row["provenance"]["generation"] = {"backend": "vllm", "versions": {"vllm": "fixture"},
                                               "seed": row["config"]["seed"]}
        aggregate(rows, seeds=(42, 43))
        rows[-1]["provenance"]["generation"]["seed"] = 42
        with self.assertRaisesRegex(BatchError, "runtime seed"):
            aggregate(rows, seeds=(42, 43))

    def test_aggregate_is_paired_not_pooled_independent_validation(self):
        records = [record_for(spec) for spec in make_plan(Path("/tmp/unused-batch"), seeds=(42, 43, 44),
                                                               train_limit=256, validation_limit=64, max_metric_calls=256)["runs"][3:]]
        for record in records:
            if record["config"]["method"] == "gepa":
                record["metrics"]["rounds"][-1]["validation"]["accuracy"] += {42: 0.125, 43: 0.0, 44: -0.125}[record["config"]["seed"]]
        result = aggregate(records, seeds=(42, 43, 44))
        self.assertEqual(result["unique_validation_examples"], 64)
        self.assertFalse(result["official_test_evaluated"])
        self.assertEqual(result["paired_delta_mean_pp"], 0)
        self.assertEqual(result["paired_delta_sample_sd_pp"], 12.5)
        self.assertEqual(result["summary"]["gepa"]["sample_sd_accuracy"], 0.125)
        self.assertEqual(result["summary"]["gepa"]["seeds"], 3)
        self.assertEqual(next(row for row in result["runs"] if row["method"] == "gepa")["metric_calls"], 516)

    def test_aggregate_rejects_unmatched_ids_initialization_and_warmup(self):
        original = [record_for(spec) for spec in make_plan(Path("/tmp/unused-batch"))["runs"][3:]]
        changed = deepcopy(original)
        changed[-1]["split"]["validation_ids"][0] = "uf-p-2/train/other"
        with self.assertRaisesRegex(BatchError, "validation_ids"):
            aggregate(changed)
        changed = deepcopy(original)
        changed[-1]["provenance"]["reward_initial_sha256"] = "0" * 64
        with self.assertRaisesRegex(BatchError, "Initial RM"):
            aggregate(changed)
        changed = deepcopy(original)
        changed[-1]["metrics"]["warmup"]["parameter_sha256"] = "0" * 64
        with self.assertRaisesRegex(BatchError, "warmup differs"):
            aggregate(changed)
        with self.assertRaisesRegex(BatchError, "exactly one"):
            aggregate(original[:-1])

    def test_subprocess_failure_stops_batch_and_records_status(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            plan = make_plan(output)
            called = []

            def fail(command, **kwargs):
                called.append(command)
                raise subprocess.CalledProcessError(1, command)

            with self.assertRaises(subprocess.CalledProcessError):
                execute_plan(plan, output, launch=fail)
            self.assertEqual(len(called), 1)
            status = json.loads((output / "batch-status.json").read_text())
            self.assertEqual(status["state"], "failed")
            self.assertEqual(status["active_run"], "gate-fixed-a")
            self.assertFalse((output / "results.json").exists())

    def test_failed_repeatability_prevents_gepa_and_measurements(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            plan = make_plan(output)
            first, second = [record_for(row) for row in plan["runs"][:2]]
            second["metrics"]["rounds"][0]["rm_train"]["loss"] = 0.8
            launched = []
            with patch("experiment.batch.completed_run", side_effect=[first, second]):
                with self.assertRaisesRegex(BatchError, "repeatability"):
                    execute_plan(plan, output, launch=lambda command, **kwargs: launched.append(command))
            self.assertEqual(len(launched), 2)
            self.assertFalse((output / "results.json").exists())

    def test_execution_reuses_completed_runs_but_refuses_an_incomplete_run(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            plan = make_plan(output)
            for spec in plan["runs"][:-1]:
                save_record(record_for(spec))
            failed = Path(plan["runs"][-1]["config"]["output"])
            failed.mkdir()
            write_json(failed / "status.json", {"state": "failed"})
            (failed / "run.log").write_text("original failure\n")
            completed_path = Path(plan["runs"][0]["config"]["output"]) / "metrics.json"
            original_mtime = completed_path.stat().st_mtime_ns
            with patch("experiment.batch.subprocess.run") as child:
                with self.assertRaisesRegex(BatchError, "Incomplete run preserved"):
                    execute_plan(plan, output, launch=child)
                child.assert_not_called()
            self.assertEqual(completed_path.stat().st_mtime_ns, original_mtime)
            self.assertEqual((failed / "run.log").read_text(), "original failure\n")
            self.assertFalse((output / "failed-attempts").exists())

    def test_execution_does_not_overwrite_invalid_completed_run(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            plan = make_plan(output)
            spec = plan["runs"][0]
            save_record(record_for(spec))
            path = Path(spec["config"]["output"])
            (path / "metrics.json").unlink()
            launched = []
            with self.assertRaisesRegex(BatchError, "Missing or invalid artifact"):
                execute_plan(plan, output, launch=lambda command, **kwargs: launched.append(command))
            self.assertFalse(launched)
            self.assertTrue(path.is_dir())
            self.assertFalse((output / "failed-attempts").exists())

    def test_partial_attempt_without_status_never_starts_a_child(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            plan = make_plan(output)
            save_record(record_for(plan["runs"][0]))
            partial = Path(plan["runs"][1]["config"]["output"])
            partial.mkdir()
            (partial / "run.log").write_text("interrupted before status was saved\n")
            with patch("experiment.batch.subprocess.run") as child:
                with self.assertRaisesRegex(BatchError, "Incomplete run preserved"):
                    execute_plan(plan, output, launch=child)
                child.assert_not_called()
            self.assertEqual((partial / "run.log").read_text(), "interrupted before status was saved\n")
            self.assertFalse((output / "failed-attempts").exists())

if __name__ == "__main__":
    unittest.main()
