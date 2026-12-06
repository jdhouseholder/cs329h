"""Exercise persisted diagnostics on completion, failure, and blocked work."""

from contextlib import redirect_stderr, redirect_stdout
import faulthandler
import io
import json
from pathlib import Path
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

from experiment.progress import event, monitor_run, phase


class ProgressTests(unittest.TestCase):
    def test_success_keeps_console_output_events_and_final_status(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            console, errors = io.StringIO(), io.StringIO()
            with redirect_stdout(console), redirect_stderr(errors), monitor_run(output):
                with phase("model.load", "Moving model to device", device="cpu"):
                    print("loader output")
                    print("loader warning", file=sys.stderr)
                status = json.loads((output / "status.json").read_text())
                self.assertEqual(status["stage"], "model.load")
                self.assertEqual(status["state"], "running")
            log = (output / "run.log").read_text()
            self.assertIn("loader output", log)
            self.assertIn("loader warning", log)
            self.assertIn("loader output", console.getvalue())
            self.assertIn("loader warning", errors.getvalue())
            events = [json.loads(line) for line in (output / "events.jsonl").read_text().splitlines()]
            self.assertEqual(json.loads((output / "status.json").read_text()), events[-1])
            self.assertEqual(events[-1]["state"], "complete")
            self.assertTrue(all(row["pid"] > 0 and row["timestamp"] for row in events))
            self.assertEqual([row["elapsed_seconds"] for row in events], sorted(row["elapsed_seconds"] for row in events))
            self.assertFalse((output / ".status.json.tmp").exists())

    def test_errors_and_interrupts_preserve_failing_stage_and_traceback(self):
        for error, expected_state in [(RuntimeError("CUDA load failed"), "failed"), (KeyboardInterrupt(), "interrupted")]:
            with self.subTest(state=expected_state), tempfile.TemporaryDirectory() as directory:
                output = Path(directory)
                with redirect_stdout(io.StringIO()), self.assertRaises(type(error)):
                    with monitor_run(output):
                        with phase("model.load", "Moving model to CUDA"):
                            raise error
                status = json.loads((output / "status.json").read_text())
                self.assertEqual(status["state"], expected_state)
                self.assertEqual(status["stage"], "model.load")
                log = (output / "run.log").read_text()
                self.assertIn("Traceback", log)
                self.assertIn(type(error).__name__, log)
                self.assertNotIn("Complete", log)

    def test_long_wait_captures_live_python_stack_without_stopping_run(self):
        real_watchdog = faulthandler.dump_traceback_later

        def fast_watchdog(timeout, **kwargs):
            real_watchdog(0.01, **kwargs)

        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            with patch("experiment.progress.faulthandler.dump_traceback_later", fast_watchdog), redirect_stdout(io.StringIO()):
                with monitor_run(output):
                    event("generation", "Waiting for model")
                    time.sleep(0.08)
            stacks = (output / "stacks.log").read_text()
            self.assertIn("Timeout", stacks)
            self.assertIn("test_long_wait_captures_live_python_stack", stacks)
            self.assertEqual(json.loads((output / "status.json").read_text())["state"], "complete")
