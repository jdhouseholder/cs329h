"""Poll one prepared final batch from the training host's systemd user manager."""

import argparse
from contextlib import redirect_stdout
import io
import os
from pathlib import Path
import subprocess

from experiment import final_runs
from experiment.provenance import atomic_json


def log(message):
    print(f"{final_runs.now()} {message}", flush=True)


def read_if_present(path):
    try:
        return final_runs.read(path)
    except FileNotFoundError:
        return {}


def progress(plan):
    for spec in plan["runs"]:
        run = Path(spec["attempts"][-1]["output"])
        status = read_if_present(run / "status.json")
        if status.get("state") == "complete":
            continue
        finished = len(read_if_present(run / "metrics.json").get("rounds", []))
        return (f"{spec['dataset']} {run.name}, {finished}/{spec['config']['rounds']} rounds, "
                f"{status.get('stage', 'waiting for trainer')}, last event {status.get('timestamp', 'pending')}")
    return "all trainers finished, verifying final artifacts"


def trainer_pids(plan):
    # A trainer can outlive the coordinator that held .execute.lock. Match the
    # actual launch arguments on the host, where nested PID namespaces are visible.
    outputs = {Path(attempt["output"]) for spec in plan["runs"] for attempt in spec["attempts"]}
    pids = []
    for proc in Path("/proc").glob("[0-9]*"):
        try:
            if proc.stat().st_uid != os.getuid():
                continue
            args = (proc / "cmdline").read_bytes().split(b"\0")
            if (b"-m", b"experiment.run") not in zip(args, args[1:]):
                continue
            for i, arg in enumerate(args):
                if arg == b"--output" and i + 1 < len(args):
                    output = args[i + 1]
                elif arg.startswith(b"--output="):
                    output = arg.split(b"=", 1)[1]
                else:
                    continue
                path = Path(os.fsdecode(output))
                if not path.is_absolute():
                    path = (proc / "cwd").resolve(strict=True) / path
                if path.resolve() in outputs:
                    pids.append(proc.name)
                    break
        except (FileNotFoundError, ProcessLookupError):
            continue
    return pids


def schedule_retry(batch, plan, spec, reason):
    previous = spec["attempts"][-1]
    run = Path(previous["output"])
    number = int(run.name.removeprefix("attempt-")) + 1
    # Sidecar logs may exist even if a trainer died before creating its directory.
    while any(run.parent.glob(f"attempt-{number:03d}*")):
        number += 1
    target = run.with_name(f"attempt-{number:03d}")
    previous["retry_reason"] = reason
    previous["retry_recorded_at"] = final_runs.now()
    spec["attempts"].append({
        "output": str(target), "started": None,
        "command": final_runs.final_command(Path(plan["root"]), spec["dataset"]) + ["--output", str(target)],
    })
    spec["config"]["output"] = str(target)
    atomic_json(batch / "plan.json", plan)
    log(f"Preserved {spec['dataset']} {run.name} and scheduled {target.name}. {reason}")


def poll(batch):
    try:
        with final_runs.batch_lock(batch):
            _, plan = final_runs.load_plan(batch)
            pids = trainer_pids(plan)
            if pids:
                log(f"Trainer still active (host PIDs {', '.join(pids)}). {progress(plan)}")
                return "running"

            # The official collector verifies saved predictions and checkpoints on CPU.
            with redirect_stdout(io.StringIO()):
                summary = final_runs.report(batch)
            if summary["complete"]:
                log("All planned datasets passed final verification.")
                return "complete"

            for spec, result in zip(plan["runs"], summary["results"], strict=True):
                if result["status"] == "complete":
                    continue
                attempt = spec["attempts"][-1]
                run = Path(attempt["output"])
                if attempt.get("started") or run.exists():
                    # A temporary environment or GPU failure should leave the original
                    # attempt selected until its pinned inputs are available for a retry.
                    final_runs.check_inputs(spec, root=Path(plan["root"]))
                    schedule_retry(batch, plan, spec, result["reason"])
                log(f"Requesting the batch executor for {spec['dataset']}.")
                break

            # Reconcile even after a crash between publishing the plan and the manifest.
            manifest = {"schema_version": 1, "final_plan": "plan.json",
                        "runs": final_runs.publication_entries(batch, plan)}
            if read_if_present(batch / "paper-runs.json") != manifest:
                atomic_json(batch / "paper-runs.json", manifest)
            return "launch"
    except RuntimeError as error:
        if not isinstance(error.__cause__, BlockingIOError):
            raise
        log(f"Batch executor active. {progress(final_runs.read(batch / 'plan.json'))}")
        return "running"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batch", type=Path)
    batch = parser.parse_args().batch.resolve()
    action = poll(batch)
    if action == "launch":
        subprocess.run(["systemctl", "--user", "start", "--no-block",
                        f"cs329h-final-run@{batch.name}.service"], check=True)
    elif action == "complete":
        subprocess.run(["systemctl", "--user", "disable", "--now",
                        f"cs329h-final-poll@{batch.name}.timer"], check=True)


if __name__ == "__main__":
    main()
