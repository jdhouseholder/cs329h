"""Tracking contracts against a real temporary MLflow store; no remote writes."""

from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from mlflow import MlflowClient

from experiment.progress import event, monitor_run
from experiment.tracking import EXPERIMENT_NAME, log_metrics, track_run


class TrackingTests(unittest.TestCase):
    def setUp(self):
        self.directory = self.enterContext(tempfile.TemporaryDirectory())
        self.root = Path(self.directory)
        self.uri = (self.root / "store").as_uri()
        self.enterContext(patch.dict("os.environ", {
            "MLFLOW_TRACKING_URI": self.uri, "MLFLOW_ALLOW_FILE_STORE": "true",
            "CS329H_MLFLOW_ENABLED": "1", "MLFLOW_EXPERIMENT_NAME": "must-not-be-used",
            "MLFLOW_EXPERIMENT_ID": "999",
        }))
        self.enterContext(redirect_stdout(io.StringIO()))
        self.client = MlflowClient(tracking_uri=self.uri)

    def output(self, name):
        path = self.root / name
        path.mkdir(parents=True)
        return path

    def test_all_run_kinds_share_one_experiment_and_retry_gets_a_new_run(self):
        batch = self.root / "batch"
        output = self.output("batch/gate-fixed-a")
        (batch / "plan.json").write_text(json.dumps({"runs": [{"name": output.name, "stage": "repeatability"}]}))
        configs = {"method": "fixed", "seed": 42, "dataset": "uf-p-2"}
        with track_run(output, configs) as first:
            pass
        with track_run(output, configs) as second:
            pass
        identifiers = [first.run_id, second.run_id]
        for kind in ("training", "official_test", "crossover"):
            with track_run(self.output(kind), configs, kind=kind) as tracker:
                identifiers.append(tracker.run_id)
        experiment = self.client.get_experiment_by_name(EXPERIMENT_NAME)
        self.assertIsNone(self.client.get_experiment_by_name("must-not-be-used"))
        self.assertEqual(len(set(identifiers)), 5)
        runs = self.client.search_runs([experiment.experiment_id])
        self.assertEqual(len(runs), 5)
        self.assertTrue(all(r.info.status == "FINISHED" for r in runs))
        gate = self.client.get_run(second.run_id)
        self.assertEqual(gate.data.tags["stage"], "gate")
        self.assertEqual(gate.data.tags["gate_type"], "repeatability")
        self.assertEqual(gate.data.tags["batch"], "batch")
        self.assertEqual(gate.data.tags["previous_attempt_run_id"], first.run_id)
        names = [run.info.run_name for run in runs]
        self.assertEqual(len(set(names)), 5)
        self.assertEqual(len({run.data.tags["run_uid"] for run in runs}), 5)
        self.assertTrue(gate.info.run_name.startswith("gate-fixed-a-"))
        saved = json.loads((output / "mlflow.json").read_text())
        self.assertEqual((saved["run_name"], saved["run_uid"]), (gate.info.run_name, gate.data.tags["run_uid"]))
        self.assertEqual(gate.data.params["seed"], "42")

    def test_training_curve_and_distinct_search_validation_metrics_keep_steps(self):
        output = self.output("gepa")
        with track_run(output, {"method": "gepa"}) as tracker:
            for step in (1, 2):
                event("reward.train", "Optimizer step complete", global_step=step,
                      mean_loss=1 / step, correct=3, pairs=4, learning_rate=9e-6)
            log_metrics("search", {"selected_accuracy": 0.75}, step=1)
            log_metrics("validation", {"accuracy": 0.5, "bad": float("nan"), "values": [1, 2]}, step=1)
        run = self.client.get_run(tracker.run_id)
        self.assertEqual(run.data.metrics["train/accuracy"], 0.75)
        self.assertEqual(run.data.metrics["search/selected_accuracy"], 0.75)
        self.assertEqual(run.data.metrics["validation/accuracy"], 0.5)
        self.assertNotIn("validation/bad", run.data.metrics)
        self.assertNotIn("validation/values", run.data.metrics)
        history = self.client.get_metric_history(tracker.run_id, "train/loss")
        self.assertEqual([(m.step, m.value) for m in history], [(1, 1), (2, 0.5)])

    def test_selection_provenance_is_visible_for_training_and_final_scoring(self):
        for kind in ("training", "official_test"):
            with self.subTest(kind=kind):
                output = self.output(kind)
                config = {"protocol": "plus-paper", "method": "gepa", "evaluation_pair": "eval",
                          "selection_source": "rollout"}
                (output / "recipe.json").write_text(json.dumps(config))
                with track_run(output, config, kind=kind) as tracker:
                    log_metrics("test", {"accuracy": 0.645})
                run = self.client.get_run(tracker.run_id)
                self.assertEqual(run.data.tags["selection_source"], "rollout")
                self.assertEqual(run.data.tags["evaluation_pair"], "eval")
                self.assertIn("recipe.json", {p.path for p in self.client.list_artifacts(tracker.run_id)})

    def test_artifacts_include_final_status_but_exclude_weights_data_and_large_logs(self):
        output = self.output("artifacts")
        (output / "reward-model").mkdir()
        (output / "reward-model/config.json").write_text("checkpoint")
        (output / "history-bundle.json").write_text("raw histories")
        (output / "test-predictions.json").write_text("prediction dump")
        (output / "config.json").write_text('{"seed": 42}')
        (output / "selected-instruction.txt").write_text("Use the history.")
        with patch("experiment.tracking.MAX_ARTIFACT_BYTES", 500):
            with track_run(output, {"seed": 42}) as tracker, monitor_run(output):
                print("large log" * 200)
        artifacts = {item.path for item in self.client.list_artifacts(tracker.run_id)}
        self.assertTrue({"config.json", "selected-instruction.txt", "status.json"} <= artifacts)
        self.assertFalse({"reward-model", "history-bundle.json", "test-predictions.json", "run.log"} & artifacts)
        path = self.client.download_artifacts(tracker.run_id, "status.json")
        self.assertEqual(json.loads(Path(path).read_text())["state"], "complete")
        self.assertIn("run.log", tracker.metadata["skipped_artifacts"])

    def test_failures_and_interrupts_close_runs_and_preserve_original_errors(self):
        for error, status in ((ValueError("training failed"), "FAILED"), (KeyboardInterrupt(), "KILLED")):
            with self.subTest(status=status):
                output = self.output(status)
                with self.assertRaises(type(error)) as raised:
                    with track_run(output, {}) as tracker, monitor_run(output):
                        raise error
                self.assertIs(raised.exception, error)
                self.assertEqual(self.client.get_run(tracker.run_id).info.status, status)
                self.assertIn("run.log", {p.path for p in self.client.list_artifacts(tracker.run_id)})

    def test_logging_failure_disables_more_uploads_without_failing_training(self):
        output = self.output("offline")
        console = io.StringIO()
        with redirect_stdout(console), track_run(output, {}) as tracker:
            with patch.object(tracker.client, "log_batch", side_effect=TimeoutError("private credential")) as send:
                log_metrics("validation", {"accuracy": 0.8})
                log_metrics("validation", {"accuracy": 0.9})
                self.assertEqual(send.call_count, 1)
            (output / "metrics.json").write_text('{"accuracy": 0.9}')
        self.assertNotIn("private credential", console.getvalue())
        self.assertEqual(json.loads((output / "metrics.json").read_text())["accuracy"], 0.9)
        self.assertEqual(self.client.get_run(tracker.run_id).info.status, "FINISHED")
        self.assertFalse(json.loads((output / "mlflow.json").read_text())["tracking_complete"])

    def test_artifact_failure_does_not_mask_training_failure_or_leave_run_open(self):
        output = self.output("failed-upload")
        (output / "config.json").write_text("{}")
        with self.assertRaisesRegex(ValueError, "original"):
            with track_run(output, {}) as tracker:
                self.enterContext(patch.object(tracker.client, "log_artifact", side_effect=TimeoutError()))
                raise ValueError("original")
        self.assertEqual(self.client.get_run(tracker.run_id).info.status, "FAILED")
        self.assertFalse(tracker.metadata["tracking_complete"])

    def test_disabled_unconfigured_and_prepare_only_never_contact_mlflow(self):
        for name, env, config in (
            ("disabled", {"CS329H_MLFLOW_ENABLED": "0"}, {}),
            ("unconfigured", {"MLFLOW_TRACKING_URI": ""}, {}),
            ("prepare", {}, {"prepare_only": True}),
        ):
            output = self.output(name)
            with patch.dict("os.environ", env), patch("mlflow.MlflowClient") as client:
                with track_run(output, config):
                    log_metrics("test", {"accuracy": 0.5})
                client.assert_not_called()
                self.assertFalse((output / "mlflow.json").exists())

    def test_server_failure_at_start_leaves_local_work_usable(self):
        output = self.output("unreachable")
        with patch("mlflow.MlflowClient", side_effect=ConnectionError()):
            with track_run(output, {}) as tracker:
                (output / "metrics.json").write_text("{}")
                log_metrics("test", {"accuracy": 0.5})
        self.assertIsNone(tracker.run_id)
        self.assertTrue((output / "metrics.json").exists())
        self.assertEqual(json.loads((output / "mlflow.json").read_text())["tracking_error"], "ConnectionError")
