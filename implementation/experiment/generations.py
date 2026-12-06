"""Append-only local generation records for inspection while a run is active."""

from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime, timezone
import json
from pathlib import Path
import time


_sink = ContextVar("generation_sink", default=None)
_context = ContextVar("generation_context", default={})
_capture = ContextVar("generation_capture", default=None)


@contextmanager
def generation_log(output):
    """Flush each complete JSONL record so failed runs retain their samples."""
    with (Path(output) / "generations.jsonl").open("a", encoding="utf-8") as handle:
        token = _sink.set(handle)
        context_token = _context.set({})
        try:
            yield
        finally:
            _context.reset(context_token)
            _sink.reset(token)


@contextmanager
def generation_context(**details):
    token = _context.set({**_context.get(), **details})
    try:
        yield
    finally:
        _context.reset(token)


def record_generation(kind, **details):
    handle = _sink.get()
    if handle is None:
        return
    record = {
        "schema_version": 1,
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
        "kind": kind, "phase": None, "round": None,
        **_context.get(), **details,
    }
    handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    handle.flush()


def generation_details(**details):
    record = _capture.get()
    if record is not None:
        record.update(details)


@contextmanager
def capture_generation(kind, **details):
    """Keep raw output and its accepted form in one record, including failures."""
    record = {"valid": False, **details}
    token = _capture.set(record)
    started = time.monotonic()
    try:
        yield record
    except BaseException as error:
        record.update(valid=False, error_type=type(error).__name__, error=str(error))
        raise
    finally:
        _capture.reset(token)
        record["duration_seconds"] = round(time.monotonic() - started, 3)
        record_generation(kind, **record)
