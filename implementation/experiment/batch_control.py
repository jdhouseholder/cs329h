"""Honor an explicit batch stop request before a later run loads data or models."""

from datetime import datetime, timezone
import json
import math
from pathlib import Path


STOP_EXIT_CODE = 75


class PlannedBatchStop(RuntimeError):
    pass


def _read(path):
    return json.loads(path.read_text())


def _final_result(batch, spec):
    path = Path(spec["config"]["output"]).resolve()
    if path != batch / spec["name"]:
        raise ValueError("Comparison run is outside its batch")
    if _read(path / "status.json").get("state") != "complete":
        raise ValueError(f"{spec['name']} is not complete")
    expected = spec["config"]["rounds"]
    rounds = _read(path / "metrics.json")["rounds"]
    if not rounds or len(rounds) != expected or rounds[-1]["round"] != expected - 1:
        raise ValueError(f"{spec['name']} has incomplete rounds")
    ids = _read(path / "split.json")["validation_ids"]
    result = rounds[-1]["validation"]
    accuracy = result["accuracy"]
    if not ids or result["examples"] != len(ids):
        raise ValueError(f"{spec['name']} has invalid validation counts")
    if isinstance(accuracy, bool) or not isinstance(accuracy, (int, float)) or not math.isfinite(accuracy) or not 0 <= accuracy <= 1:
        raise ValueError(f"{spec['name']} has invalid accuracy")
    return accuracy, ids


def check_batch_stop(output):
    """Only control planned children in the request's own batch directory.

    This runs in newly launched children as well as newer batch launchers, so
    it also works when the current launcher predates this control mechanism.
    """
    output = Path(output).resolve()
    batch = output.parent
    request_path = batch / "stop-request.json"
    if not request_path.is_file() or not (batch / "plan.json").is_file():
        return
    specs = _read(batch / "plan.json").get("runs", [])
    current = next((i for i, spec in enumerate(specs)
                    if spec.get("config", {}).get("output")
                    and Path(spec["config"]["output"]).resolve() == output), None)
    if current is None:
        return
    request = _read(request_path)
    after = next((i for i, spec in enumerate(specs) if spec["name"] == request.get("after_run")), None)
    if after is not None and current <= after:
        return
    ack = {"timestamp": datetime.now(timezone.utc).isoformat(), "request": request,
           "blocked_run": specs[current]["name"], "decision": "review"}
    try:
        if after is None or request.get("condition") != "no_gain_vs_fixed":
            raise ValueError("Unknown stop condition or after_run")
        reference = next(spec for spec in specs if spec["name"] == request.get("reference_run"))
        candidate = specs[after]
        if candidate["config"]["method"] != "gepa" or reference["config"]["method"] != "fixed":
            raise ValueError("Stop comparison must be GEPA versus fixed")
        if candidate["config"]["seed"] != reference["config"]["seed"]:
            raise ValueError("Stop comparison has different seeds")
        accuracy, ids = _final_result(batch, candidate)
        fixed_accuracy, fixed_ids = _final_result(batch, reference)
        if ids != fixed_ids:
            raise ValueError("Stop comparison has different validation examples")
        ack.update(gepa_accuracy=accuracy, fixed_accuracy=fixed_accuracy,
                   decision="stop" if accuracy <= fixed_accuracy else "continue")
        ack["message"] = (f"{candidate['name']} final accuracy {accuracy:.2%}; "
                          f"{reference['name']} {fixed_accuracy:.2%}. " +
                          ("Stopping as requested before the next run." if ack["decision"] == "stop"
                           else "GEPA improved; the requested stop condition was not met."))
    except (OSError, ValueError, KeyError, TypeError, StopIteration) as error:
        ack["message"] = f"Stopped for review before the next run: {error}"
    temporary = batch / "stop-ack.json.tmp"
    temporary.write_text(json.dumps(ack, indent=2) + "\n")
    temporary.replace(batch / "stop-ack.json")
    if ack["decision"] != "continue":
        raise PlannedBatchStop(ack["message"])
