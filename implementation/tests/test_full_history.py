"""A longer trajectory must keep histories and RM exposure matched and auditable."""

import argparse
from contextlib import redirect_stdout
from copy import deepcopy
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from experiment.batch import BatchError, run_command, write_json
from experiment.full_history import main, make_plan, preflight, validate_snapshots, write_trajectory
from experiment.history import file_hash
from test_data import example
from test_history import bundle_for


class FullHistoryTests(unittest.TestCase):
    def setUp(self):
        self.directory = self.enterContext(tempfile.TemporaryDirectory())
        self.root = Path(self.directory)
        self.source = self.root / "failed-gepa"
        self.source.mkdir()
        train, validation = [example(1), example(2)], [example(3)]
        split = {"train_ids": [row.example_id for row in train],
                 "validation_ids": [row.example_id for row in validation],
                 "train_source_sha256": "source", "test_source_sha256": "source"}
        config = {
            "dataset": "uf-p-2", "method": "gepa", "seed": 42, "split_seed": 42,
            "search_objective": "probability",
            "validation_fraction": 0.1, "train_limit": 2, "validation_limit": 1,
            "rounds": 2, "epochs": 1, "batch_size": 1, "rm_scheduler": "plus",
            "reflection_tokens": 2048, "reflection_minibatch_size": 1,
            "max_metric_calls": 32, "max_input_tokens": 30720, "evaluate_test": False,
            "history_bundle": str(self.root / "old-input-may-disappear.json"),
            "output": str(self.source), "prepare_only": False,
        }
        bundle = self.source / "history-bundle.json"
        value = bundle_for(train + validation, split=deepcopy(split), settings={"dataset": "uf-p-2", "max_input_tokens": 30720})
        write_json(bundle, value)
        split["history"] = {"sha256": file_hash(bundle)}
        for name, data in (("config", config), ("split", split), ("status", {"state": "failed"})):
            write_json(self.source / f"{name}.json", data)
        (self.source / "seed-instruction.txt").write_text(train[0].seed_instruction + "\n")
        self.original = {p.name: p.read_bytes() for p in self.source.iterdir()}
        self.output = self.root / "trajectory"

    def test_failed_run_inputs_are_snapshotted_for_ten_matched_rounds_and_one_seed(self):
        plan = make_plan(self.source, self.output)
        validate_snapshots(plan, self.output)
        self.assertEqual(plan["seeds"], [42])
        self.assertEqual(plan["training_budget"]["total_optimizer_steps_per_method"], 22)
        self.assertEqual(plan["methods"], ["fixed", "gepa"])
        for spec in plan["runs"]:
            config = spec["config"]
            self.assertEqual((config["rounds"], config["epochs"]), (10, 1))
            self.assertNotIn("reflection_mode", config)
            self.assertEqual(config["max_input_tokens"], 30720)
            self.assertEqual(config["search_objective"], "log_probability")
            self.assertEqual(Path(config["history_bundle"]).read_bytes(), self.original["history-bundle.json"])
            self.assertNotIn("prepare_only", config)
            command = run_command(config)
            self.assertEqual(command[command.index("--rounds") + 1], "10")
            self.assertNotIn("--evaluate-test", command)
        self.assertEqual({p.name: p.read_bytes() for p in self.source.iterdir()}, self.original)

    def test_overrides_update_both_methods_without_changing_history_or_split(self):
        plan = make_plan(self.source, self.output, rounds=12, epochs=2, seed=43, max_metric_calls=64)
        validate_snapshots(plan, self.output)
        self.assertEqual(plan["training_budget"]["total_optimizer_steps_per_method"], 52)
        for spec in plan["runs"]:
            config = spec["config"]
            self.assertEqual((config["rounds"], config["epochs"], config["seed"], config["max_metric_calls"]), (12, 2, 43, 64))
            self.assertEqual(config["split_seed"], 42)

    def test_generation_backend_is_matched_and_cannot_change_when_executing(self):
        plan = make_plan(self.source, self.output,
                         generation={"generation_backend": "vllm", "summary_batch_size": 4})
        validate_snapshots(plan, self.output)
        self.assertTrue(all(spec["config"]["generation_backend"] == "vllm" for spec in plan["runs"]))
        self.assertTrue(all(spec["config"]["summary_batch_size"] == 4 for spec in plan["runs"]))
        with patch("sys.argv", ["trajectory", "--execute", str(self.output), "--generation-backend", "transformers"]), \
                redirect_stdout(io.StringIO()), self.assertRaises(SystemExit):
            main()

    def test_changed_history_or_missing_full_history_fails_before_creating_output(self):
        bundle = self.source / "history-bundle.json"
        bundle.write_bytes(bundle.read_bytes() + b"\n")
        with self.assertRaisesRegex(ValueError, "bundle changed"):
            make_plan(self.source, self.output)
        self.assertFalse(self.output.exists())
        bundle.write_bytes(self.original["history-bundle.json"])
        split = json.loads((self.source / "split.json").read_text())
        split.pop("history")
        write_json(self.source / "split.json", split)
        with self.assertRaisesRegex(BatchError, "no saved full-history"):
            make_plan(self.source, self.output)
        self.assertFalse(self.output.exists())

    def test_preflight_uses_actual_full_history_settings_and_rejects_tampered_snapshots(self):
        plan = make_plan(self.source, self.output)
        with patch("experiment.full_history.prepare") as prepare:
            preflight(plan, self.output)
        args, destination = prepare.call_args.args
        self.assertIsInstance(args, argparse.Namespace)
        self.assertEqual(args.history_bundle, str(self.output / "history-bundle.json"))
        self.assertEqual(args.max_input_tokens, 30720)
        self.assertEqual(destination, self.output / "data-check")
        (self.output / "history-bundle.json").write_text("changed")
        with patch("experiment.full_history.prepare") as prepare:
            with self.assertRaisesRegex(BatchError, "bundle changed"):
                preflight(plan, self.output)
            prepare.assert_not_called()

    def test_plan_only_does_not_launch_and_execution_uses_saved_plan(self):
        arguments = ["trajectory", "--from-run", str(self.source), "--output", str(self.output), "--plan-only"]
        with patch("sys.argv", arguments), patch("experiment.full_history.preflight"), \
                patch("experiment.full_history.execute_plan") as execute, redirect_stdout(io.StringIO()):
            main()
        execute.assert_not_called()
        saved = (self.output / "plan.json").read_bytes()
        with patch("sys.argv", ["trajectory", "--execute", str(self.output)]), \
                patch("experiment.full_history.preflight"), patch("experiment.full_history.execute_plan") as execute, \
                redirect_stdout(io.StringIO()):
            main()
        self.assertEqual(execute.call_args.args[1], self.output)
        self.assertEqual((self.output / "plan.json").read_bytes(), saved)

    def test_report_compares_only_completed_matching_rounds(self):
        plan = make_plan(self.source, self.output)
        split = json.loads(self.original["split.json"])
        for spec in plan["runs"]:
            path = Path(spec["config"]["output"])
            path.mkdir()
            write_json(path / "config.json", spec["config"])
            write_json(path / "split.json", split)
            count = 2 if spec["config"]["method"] == "fixed" else 1
            accuracy = 0.5 if count == 2 else 0.75
            write_json(path / "metrics.json", {
                "warmup": {"optimizer_steps": 2},
                "rounds": [{"round": i, "rm_train": {"optimizer_steps": 2},
                            "validation": {"examples": 1, "accuracy": accuracy, "mean_preference_probability": 0.6}}
                           for i in range(count)],
            })
        with redirect_stdout(io.StringIO()):
            write_trajectory(plan, self.output)
        rows = json.loads((self.output / "trajectory.json").read_text())["rounds"]
        self.assertEqual(len(rows), 3)
        gepa = next(row for row in rows if row["method"] == "gepa")
        self.assertEqual(gepa["gepa_minus_fixed_pp"], 25)
        self.assertEqual(gepa["cumulative_rm_optimizer_steps"], 4)
        self.assertTrue((self.output / "trajectory.csv").is_file())


if __name__ == "__main__":
    unittest.main()
