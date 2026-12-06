"""Timestamped console/file progress and automatic traces during long waits."""

from contextlib import contextmanager, redirect_stderr, redirect_stdout
from datetime import datetime, timezone
import faulthandler
import json
import os
import sys
import time
import traceback

from experiment.tracking import record_event
from experiment.generations import generation_log

_active = None


class Tee:
    def __init__(self, stream, log):
        self.stream, self.log = stream, log

    def write(self, text):
        self.stream.write(text)
        self.log.write(text)
        self.flush()
        return len(text)

    def flush(self):
        self.stream.flush()
        self.log.flush()

    def __getattr__(self, name):
        return getattr(self.stream, name)


class Reporter:
    def __init__(self, output, events, stacks):
        self.output, self.events, self.stacks = output, events, stacks
        self.started = time.monotonic()
        self.stage = "run"

    def record(self, stage, message, state="running", **details):
        self.stage = stage
        row = {
            "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "elapsed_seconds": round(time.monotonic() - self.started, 3),
            "pid": os.getpid(), "state": state, "stage": stage, "message": message, **details,
        }
        serialized = json.dumps(row, default=str)
        self.events.write(serialized + "\n")
        self.events.flush()
        temporary = self.output / ".status.json.tmp"
        temporary.write_text(serialized + "\n")
        temporary.replace(self.output / "status.json")
        # A long interval without a progress event captures where execution is
        # waiting, including Python frames above a blocked CUDA/native call.
        faulthandler.cancel_dump_traceback_later()
        if state == "running":
            faulthandler.dump_traceback_later(60, repeat=True, file=self.stacks)
        return row


def event(stage, message, **details):
    if _active is not None:
        row = _active.record(stage, message, **details)
        prefix = f"{row['timestamp']} +{row['elapsed_seconds']:.1f}s"
    else:
        prefix = datetime.now(timezone.utc).isoformat(timespec="seconds")
    extra = " ".join(f"{key}={value}" for key, value in details.items())
    print(f"[{prefix}] {stage}: {message}" + (f" ({extra})" if extra else ""), flush=True)
    record_event(stage, details)


@contextmanager
def phase(stage, message, **details):
    started = time.monotonic()
    event(stage, message, **details)
    yield
    event(stage, "Finished", duration_seconds=round(time.monotonic() - started, 3))


@contextmanager
def monitor_run(output):
    global _active
    previous = _active
    with (
        (output / "run.log").open("a", buffering=1) as log,
        (output / "events.jsonl").open("a", buffering=1) as events,
        (output / "stacks.log").open("a", buffering=1) as stacks,
        generation_log(output),
        redirect_stdout(Tee(sys.stdout, log)),
        redirect_stderr(Tee(sys.stderr, log)),
    ):
        _active = Reporter(output, events, stacks)
        try:
            event("run", "Starting", output=str(output))
            yield
        except BaseException as error:
            event(_active.stage, str(error) or type(error).__name__,
                  state="interrupted" if isinstance(error, KeyboardInterrupt) else "failed",
                  error_type=type(error).__name__)
            traceback.print_exception(type(error), error, error.__traceback__, file=log)
            raise
        else:
            event("run", "Complete", state="complete")
        finally:
            faulthandler.cancel_dump_traceback_later()
            _active = previous
