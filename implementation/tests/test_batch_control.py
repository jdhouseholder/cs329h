import argparse
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from experiment.batch import execute_plan
from experiment.batch_control import PlannedBatchStop, check_batch_stop
from experiment.run import main, run
from experiment.status import render


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


class BatchControlTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.plan = {"runs": [
            {"name": name, "stage": "measurement", "config": {
                "output": str(self.root / name), "rounds": 2, "seed": seed, "method": method}}
            for name, method, seed in [("fixed-43", "fixed", 43), ("gepa-43", "gepa", 43), ("none-44", "none", 44)]
        ]}
        save(self.root / "plan.json", self.plan)
        save(self.root / "stop-request.json", {"after_run": "gepa-43", "condition": "no_gain_vs_fixed",
                                              "reference_run": "fixed-43", "reason": "User requested"})
        self.complete("fixed-43", .75)
        self.complete("gepa-43", .5)

    def complete(self, name, accuracy):
        path = self.root / name
        save(path / "status.json", {"state": "complete"})
        save(path / "config.json", next(spec["config"] for spec in self.plan["runs"] if spec["name"] == name))
        save(path / "split.json", {"validation_ids": ["a", "b", "c", "d"]})
        save(path / "metrics.json", {"rounds": [{"round": i, "validation": {"examples": 4, "accuracy": accuracy}}
                                               for i in range(2)]})

    def test_current_run_and_unrelated_runs_are_not_blocked(self):
        for output in (self.root / "fixed-43", self.root / "gepa-43", self.root / "standalone", self.root / "other-batch" / "none-44"):
            check_batch_stop(output)
        self.assertFalse((self.root / "stop-ack.json").exists())

    def test_losing_or_tied_gepa_stops_next_run_before_output_creation(self):
        for accuracy in (.5, .75):
            with self.subTest(accuracy=accuracy):
                self.complete("gepa-43", accuracy)
                args = argparse.Namespace(output=str(self.root / "none-44"), dataset="uf-p-2", method="none", seed=44)
                with patch("experiment.run._run", side_effect=AssertionError("Models/data must not run")):
                    with self.assertRaises(PlannedBatchStop):
                        run(args)
                self.assertFalse((self.root / "none-44").exists())
                self.assertEqual(json.loads((self.root / "stop-ack.json").read_text())["decision"], "stop")

    def test_improved_gepa_allows_next_run(self):
        self.complete("gepa-43", 1.0)
        check_batch_stop(self.root / "none-44")
        self.assertEqual(json.loads((self.root / "stop-ack.json").read_text())["decision"], "continue")

    def test_incomplete_or_unmatched_evidence_stops_for_review(self):
        for failure in ("missing", "running", "rounds", "ids"):
            with self.subTest(failure=failure):
                self.complete("gepa-43", .5)
                path = self.root / "gepa-43"
                if failure == "missing":
                    (path / "metrics.json").unlink()
                elif failure == "running":
                    save(path / "status.json", {"state": "running"})
                elif failure == "rounds":
                    save(path / "metrics.json", {"rounds": []})
                else:
                    save(path / "split.json", {"validation_ids": ["different", "b", "c", "d"]})
                with self.assertRaises(PlannedBatchStop):
                    check_batch_stop(self.root / "none-44")
                self.assertEqual(json.loads((self.root / "stop-ack.json").read_text())["decision"], "review")

    def test_child_exit_and_legacy_status_are_explicit(self):
        with patch("sys.argv", ["experiment.run", "--output", str(self.root / "none-44"), "--method", "none"]):
            with self.assertRaises(SystemExit) as caught:
                main()
        self.assertEqual(caught.exception.code, 75)
        save(self.root / "batch-status.json", {"state": "failed", "active_run": "none-44"})
        output = render(self.root)
        self.assertIn("intentionally stopped", output)
        self.assertIn("Legacy launcher recorded exit 75", output)
        self.assertNotIn("Active: none-44", output)
        (self.root / "stop-request.json").unlink()
        self.assertNotIn("intentionally stopped", render(self.root))

    def test_new_launcher_stops_cleanly_without_launching_another_child(self):
        with patch("experiment.batch.completed_or_unstarted", side_effect=lambda spec, output: {"name": spec["name"]}), \
                patch("experiment.batch.compare_matched"), \
                patch("experiment.batch.subprocess.run") as launch:
            execute_plan(self.plan, self.root, launch=launch)
        launch.assert_not_called()
        status = json.loads((self.root / "batch-status.json").read_text())
        self.assertEqual(status["state"], "stopped")
        self.assertEqual(status["completed_runs"], ["fixed-43", "gepa-43"])


if __name__ == "__main__":
    unittest.main()
