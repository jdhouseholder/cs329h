#!/usr/bin/env python3
"""Publish selected prompts to an existing MLflow run without touching training."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import time


def read_json(path):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def selected_prompts(output):
    """Use the committed selection, not a candidate still under consideration."""
    selections = {}
    metrics = read_json(output / "metrics.json") or {}
    for record in metrics.get("rounds", []):
        index = record["round"]
        path = output / f"instruction-{index}.txt"
        if path.is_file():
            instruction = path.read_text().strip()
            if instruction:
                selections[index] = (instruction, record.get("search", {}))
    # Search completes before RM training and reporting. Expose its committed
    # selection immediately, even when instruction-N.txt has not been saved yet.
    for path in output.glob("search-*.json"):
        try:
            index = int(path.stem.removeprefix("search-"))
            search = read_json(path)
            candidates = read_json(output / f"gepa-round-{index}" / "candidates.json")
            instruction = candidates[search["selected_candidate"]]["summary_instructions"].strip()
            if instruction:
                selections[index] = (instruction, search)
        except (TypeError, KeyError, IndexError, ValueError, AttributeError):
            # The writer may still be creating either artifact. Retry next poll.
            continue
    return [(index, *selections[index]) for index in sorted(selections)]


def upload_selected_prompts(client, run_id, output, state):
    """Backfill history once and keep one clearly named current selection."""
    records = selected_prompts(output)
    uploaded = 0
    state.setdefault("rounds", {})
    latest = None
    for index, instruction, search in records:
        artifact = f"prompts/round-{index + 1:03d}.txt"
        metadata = {"round": index + 1, "round_index": index, "artifact": artifact,
                    "instruction": instruction, "search": search}
        digest = hashlib.sha256(json.dumps(metadata, sort_keys=True).encode()).hexdigest()
        if state["rounds"].get(str(index)) != digest:
            client.log_text(run_id, instruction + "\n", artifact)
            state["rounds"][str(index)] = digest
            uploaded += 1
        latest = (instruction, metadata, digest)
    if latest is not None and state.get("latest") != latest[2]:
        instruction, metadata, digest = latest
        client.log_text(run_id, instruction + "\n", "prompts/latest.txt")
        client.log_dict(run_id, metadata, "prompts/latest.json")
        client.set_tag(run_id, "selected_prompt_round", str(metadata["round"]))
        client.set_tag(run_id, "selected_prompt_artifact", metadata["artifact"])
        state["latest"] = digest
    return uploaded


def alive(pid):
    if pid is None:
        return True
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--watch", type=float, default=0, metavar="SECONDS")
    parser.add_argument("--owner-pid", type=int, help="Exit after the launcher/training process ends.")
    args = parser.parse_args()
    if args.watch < 0:
        parser.error("--watch must be nonnegative")
    output = args.output.expanduser().resolve()
    for key, value in {"MLFLOW_HTTP_REQUEST_TIMEOUT": "5", "MLFLOW_HTTP_REQUEST_MAX_RETRIES": "0",
                       "MLFLOW_ARTIFACT_UPLOAD_DOWNLOAD_TIMEOUT": "5", "MLFLOW_DISABLE_AGENT_HINT": "1"}.items():
        os.environ.setdefault(key, value)
    from mlflow import MlflowClient

    state_path = output / "prompt-upload-state.json"
    state = read_json(state_path) or {}
    client, run_id = None, None
    terminal_failures = 0
    while True:
        status = read_json(output / "status.json") or {}
        terminal = status.get("state") in {"complete", "failed", "interrupted"} or not alive(args.owner_pid)
        try:
            tracking = read_json(output / "mlflow.json")
            if not tracking or not tracking.get("run_id"):
                if terminal:
                    return
                if not args.watch:
                    raise ValueError("No existing MLflow run metadata")
            else:
                if client is None:
                    run_id = tracking["run_id"]
                    client = MlflowClient(tracking_uri=tracking["tracking_uri"])
                    remote = client.get_run(run_id)
                    if remote.data.tags.get("output") != str(output):
                        raise ValueError("MLflow output tag does not match this run directory")
                    if state.get("run_id") != run_id:
                        state = {"run_id": run_id}
                uploaded = upload_selected_prompts(client, run_id, output, state)
                temporary = state_path.with_suffix(".json.tmp")
                temporary.write_text(json.dumps(state, indent=2) + "\n")
                temporary.replace(state_path)
                if uploaded:
                    print(f"Uploaded {uploaded} selected prompt(s); latest round {max(map(int, state['rounds'])) + 1}.", flush=True)
                if terminal or not args.watch:
                    return
        except Exception as error:
            # Exceptions may contain auth details. Keep the uploader independent
            # of training and retry without changing the MLflow run's lifecycle.
            print(f"Prompt upload failed ({type(error).__name__}); will retry.", flush=True)
            client = None
            if terminal:
                terminal_failures += 1
            if not args.watch or terminal_failures >= 3:
                raise SystemExit(1) from None
        time.sleep(args.watch)


if __name__ == "__main__":
    main()
