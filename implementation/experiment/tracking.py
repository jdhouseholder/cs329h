"""Best-effort tracking for future runs in one project-wide MLflow experiment."""

from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import time
import uuid
from urllib.parse import urlsplit, urlunsplit

EXPERIMENT_NAME = "cs329h"
_active = ContextVar("experiment_tracking", default=None)
ARTIFACT_PATTERNS = (
    "config.json", "recipe.json", "metrics.json", "results.json", "results.csv", "provenance.json",
    "data-audit.json", "split.json", "rm-training.json", "environment.freeze.txt",
    "status.json", "seed-instruction.txt", "selected-instruction.txt", "instruction-*.txt",
    "search-*.json", "summary-rejections-*.json", "summary-contract.txt", "reflection-*.txt",
    "run.log", "events.jsonl",
)
MAX_ARTIFACT_BYTES = 5 * 1024**2
MAX_TOTAL_ARTIFACT_BYTES = 20 * 1024**2


def numeric_values(values, prefix=""):
    """Flatten scalar measurements; lists and nonfinite values are not metrics."""
    result = {}
    for key, value in values.items():
        name = f"{prefix}/{key}" if prefix else key
        if isinstance(value, dict):
            result.update(numeric_values(value, name))
        elif isinstance(value, (int, float)) and math.isfinite(value):
            result[name] = float(value)
    return result


def unique_run_uid():
    """Sortable UTC launch time plus random bits; unique per tracked attempt."""
    return f"{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}-{uuid.uuid4().hex[:8]}"


def run_tags(output, config, kind):
    batch = output.parent
    tags = {"project": EXPERIMENT_NAME, "kind": kind, "stage": "measurement" if kind == "training" else kind,
            "batch": batch.name if batch.name != "outputs" else "standalone", "output": str(output)}
    for key in ("method", "seed", "dataset", "protocol", "evaluation_pair"):
        if key in config:
            tags[key] = str(config[key])
    if config.get("protocol") == "plus-paper":
        from experiment.protocol import saved_selection_source

        selection = saved_selection_source(config)
        tags["selection_source"] = selection
    tags["history"] = "expanded" if config.get("history_bundle") else "released"
    plan_path = batch / "plan.json"
    if kind == "training" and plan_path.is_file():
        plan = json.loads(plan_path.read_text())
        for spec in plan.get("runs", []):
            if isinstance(spec, dict) and spec.get("name") == output.name:
                stage = spec.get("stage", "measurement")
                tags["stage"] = "measurement" if stage == "measurement" else "gate"
                if stage != "measurement":
                    tags["gate_type"] = stage
                break
    source = config.get("source_run")
    if source:
        tags["source_run"] = str(source)
        source_tracking = Path(source) / "mlflow.json"
        if source_tracking.is_file():
            saved = json.loads(source_tracking.read_text())
            if saved.get("experiment_name") == EXPERIMENT_NAME and saved.get("run_id"):
                tags["source_run_id"] = saved["run_id"]
    return tags


class TrackingRun:
    def __init__(self, output, config, kind="training", tags=None):
        self.output, self.config, self.kind = Path(output).resolve(), config, kind
        self.extra_tags = tags or {}
        self.client = None
        self.run_id = None
        self.run_uid = None
        self.failed = False
        self.metadata = {}
        self.uri = os.environ.get("MLFLOW_TRACKING_URI", "")
        self.enabled = bool(self.uri) and os.environ.get("CS329H_MLFLOW_ENABLED", "1") != "0"
        self.enabled = self.enabled and not config.get("prepare_only", False)

    def _save(self):
        temporary = self.output / ".mlflow.json.tmp"
        temporary.write_text(json.dumps(self.metadata, indent=2) + "\n")
        temporary.replace(self.output / "mlflow.json")

    def _failure(self, error):
        # HTTP exceptions may contain credentials or sensitive request bodies.
        if not self.failed:
            print(f"MLflow tracking unavailable ({type(error).__name__}); continuing with local outputs.", flush=True)
        self.failed = True
        self.metadata["tracking_error"] = type(error).__name__
        self.metadata["tracking_complete"] = False
        try:
            self._save()
        except OSError:
            pass

    def start(self):
        if not self.enabled:
            return
        try:
            # Bound outages instead of using the client's long retry defaults.
            os.environ.setdefault("MLFLOW_HTTP_REQUEST_TIMEOUT", "5")
            os.environ.setdefault("MLFLOW_HTTP_REQUEST_MAX_RETRIES", "0")
            os.environ.setdefault("MLFLOW_ARTIFACT_UPLOAD_DOWNLOAD_TIMEOUT", "5")
            from mlflow import MlflowClient
            from mlflow.entities import Param

            self.client = MlflowClient(tracking_uri=self.uri)
            experiment = self.client.get_experiment_by_name(EXPERIMENT_NAME)
            if experiment is None:
                try:
                    self.client.create_experiment(EXPERIMENT_NAME, tags={"project": EXPERIMENT_NAME})
                except Exception:
                    # Another concurrently launched run may have created it.
                    if self.client.get_experiment_by_name(EXPERIMENT_NAME) is None:
                        raise
                experiment = self.client.get_experiment_by_name(EXPERIMENT_NAME)
            tags = {**run_tags(self.output, self.config, self.kind), **self.extra_tags}
            previous_path = self.output / "mlflow.json"
            if previous_path.is_file():
                previous = json.loads(previous_path.read_text()).get("run_id")
                if previous:
                    tags["previous_attempt_run_id"] = previous
            # MLflow's run_id is already unique, but the display name was the
            # output directory's name, so retries and reruns of one condition
            # were indistinguishable in the UI. Give every attempt its own.
            self.run_uid = unique_run_uid()
            run_name = f"{self.output.name}-{self.run_uid}"
            tags["run_uid"] = self.run_uid
            run = self.client.create_run(experiment.experiment_id, tags=tags, run_name=run_name)
            self.run_id = run.info.run_id
            parsed = urlsplit(self.uri)
            public_uri = urlunsplit((parsed.scheme, parsed.netloc.split("@")[-1], parsed.path, "", ""))
            self.metadata = {"experiment_name": EXPERIMENT_NAME, "experiment_id": experiment.experiment_id,
                             "run_id": self.run_id, "run_uid": self.run_uid, "run_name": run_name,
                             "tracking_uri": public_uri, "status": "RUNNING"}
            if "previous_attempt_run_id" in tags:
                self.metadata["previous_attempt_run_id"] = tags["previous_attempt_run_id"]
            if parsed.scheme in ("http", "https"):
                self.metadata["url"] = f"{public_uri.rstrip('/')}/#/experiments/{experiment.experiment_id}/runs/{self.run_id}"
            self._save()
            params = [Param(key, str(value) if not isinstance(value, (dict, list)) else json.dumps(value, sort_keys=True))
                      for key, value in self.config.items()]
            for offset in range(0, len(params), 100):
                self.client.log_batch(self.run_id, params=params[offset:offset + 100], synchronous=True)
            print(f"MLflow: {self.metadata.get('url', self.run_id)}", flush=True)
        except Exception as error:
            self._failure(error)

    def metrics(self, prefix, values, step=0):
        if not self.run_id or self.failed:
            return
        try:
            from mlflow.entities import Metric

            timestamp = int(time.time() * 1000)
            metrics = [Metric(key, value, timestamp, step) for key, value in numeric_values(values, prefix).items()]
            if metrics:
                self.client.log_batch(self.run_id, metrics=metrics, synchronous=True)
        except Exception as error:
            self._failure(error)

    def finish(self, status):
        if not self.run_id:
            return
        if not self.failed:
            try:
                skipped, total = [], 0
                # Explicit root-level allowlist excludes checkpoints, raw histories,
                # summary caches, prediction dumps, and pickled GEPA state.
                paths = sorted({path for pattern in ARTIFACT_PATTERNS for path in self.output.glob(pattern)})
                for path in paths:
                    if path.is_symlink() or not path.is_file():
                        continue
                    size = path.stat().st_size
                    if size > MAX_ARTIFACT_BYTES or total + size > MAX_TOTAL_ARTIFACT_BYTES:
                        skipped.append(path.name)
                        continue
                    self.client.log_artifact(self.run_id, str(path))
                    total += size
                self.metadata["skipped_artifacts"] = skipped
            except Exception as error:
                self._failure(error)
        # Try to close the remote run even when a metric/artifact upload failed.
        try:
            self.client.set_terminated(self.run_id, status=status)
            self.metadata["status"] = status
        except Exception as error:
            self._failure(error)
        self.metadata["tracking_complete"] = not self.failed
        try:
            self._save()
        except OSError as error:
            self._failure(error)


@contextmanager
def track_run(output, config, *, kind="training", tags=None):
    tracker = TrackingRun(output, config, kind, tags)
    token = _active.set(tracker)
    status = "FINISHED"
    try:
        tracker.start()
        yield tracker
    except BaseException as error:
        status = "KILLED" if isinstance(error, (KeyboardInterrupt, SystemExit)) else "FAILED"
        raise
    finally:
        try:
            tracker.finish(status)
        finally:
            _active.reset(token)


def log_metrics(prefix, values, step=0):
    tracker = _active.get()
    if tracker is not None:
        tracker.metrics(prefix, values, step)


def record_event(stage, details):
    if _active.get() is not None and stage == "reward.train" and "global_step" in details and "mean_loss" in details:
        values = {"loss": details["mean_loss"], "learning_rate": details["learning_rate"],
                  "accuracy": details["correct"] / details["pairs"]}
        log_metrics("train", values, step=details["global_step"])
