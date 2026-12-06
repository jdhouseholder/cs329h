"""Reuse warmup summaries from durable generation logs, including partial runs."""

import hashlib
import json
from pathlib import Path

from experiment.inference import settings as inference_settings, sampling_identity
from experiment.progress import event
from experiment.provenance import atomic_json, json_digest
from experiment.summary import MAX_SUMMARY_WORDS, render_plus_instruction


_TRAINING_PHASES = ("warmup", "rollout", "search", "train_summary_check", "rm_train")


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _hash(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def is_gate(output):
    """Keep even legacy saved repeatability/quality gates on fresh generation."""
    plan = Path(output).parent / "plan.json"
    if not plan.is_file():
        return False
    return any(
        Path(spec["config"]["output"]).resolve() == Path(output).resolve()
        and spec["stage"] in {"repeatability", "gepa-validity"}
        for spec in _read(plan).get("runs", [])
    )


def generation_identity(config, provenance, environment_sha256, execution_inputs=None):
    """Exclude RM budgets; include everything defining frozen generation.

    Histories and instructions are hashed separately for each cache entry. A
    model name alone cannot identify mutable local weights, so runs without a
    pinned model revision or source/runtime provenance are not reusable.
    """
    revision = provenance.get("models", {}).get("summarizer_revision")
    if not revision or not environment_sha256 or not provenance.get("torch"):
        return None
    # The freeze file and snapshot name can stay the same when an installed
    # package or a local tokenizer/weight file changes. Use the bytes and
    # environments fingerprinted at startup, including for historical runs.
    inputs = execution_inputs or {}
    model = inputs.get("models", {}).get("summarizer", {})
    trainer = inputs.get("runtime") or {}
    if (model.get("revision") != revision or not model.get("files_sha256")
            or not trainer.get("python") or not trainer.get("packages")):
        return None
    generation = inference_settings(config)
    backend = generation["generation_backend"]
    sources = provenance.get("experiment_source_sha256", {})
    required = ["adapter.py", "generations.py", "models.py", "summary.py", "inference.py"]
    runtime = {"torch": provenance["torch"]}
    worker = None
    if backend == "vllm":
        required += ["vllm_backend.py", "vllm_worker.py"]
        runtime = provenance.get("generation", {})
        worker = inputs.get("generation_runtime") or {}
        if (runtime.get("backend") != "vllm" or not runtime.get("versions")
                or not worker.get("python") or not worker.get("packages")):
            return None
    if any(not sources.get(name) for name in required):
        return None
    return {
        "version": 4,
        "summarizer_files_sha256": json_digest(model["files_sha256"]),
        "trainer_runtime_sha256": json_digest(trainer),
        "worker_runtime_sha256": json_digest(worker) if worker is not None else None,
        "summary_protocol": "plus" if config.get("protocol") == "plus-paper" else "fixed",
        "plus_actor_postprocessing": config.get("plus_actor_postprocessing", False),
        "summary_task_version": config.get("summary_task_version", "legacy"),
        "summary_task_template": render_plus_instruction("", config.get("summary_task_version", "legacy")),
        "summarizer": config["summarizer"], "revision": revision,
        "backend": backend, "runtime": runtime,
        "device": config["device"],
        "max_input_tokens": config["max_input_tokens"],
        "summary_tokens": config["summary_tokens"],
        "sampling": sampling_identity(config),
        # vLLM sizes its engine context using both output budgets.
        "reflection_tokens": config.get("reflection_tokens", 2048) if backend == "vllm" else None,
        "summary_batch_size": generation["summary_batch_size"] if backend == "vllm" else 1,
        "vllm_max_num_seqs": generation["vllm_max_num_seqs"] if backend == "vllm" else None,
        "vllm_max_num_batched_tokens": generation["vllm_max_num_batched_tokens"] if backend == "vllm" else None,
        "vllm_memory_fraction": generation["vllm_memory_fraction"] if backend == "vllm" else None,
        "deterministic": provenance.get("deterministic"),
        "tf32": provenance.get("tf32"),
        "cublas_workspace_config": provenance.get("cublas_workspace_config"),
        "environment_sha256": environment_sha256,
        "source_sha256": {name: sources[name] for name in required},
    }


def _run_identity(output):
    freeze = output / "environment.freeze.txt"
    inputs = output / "execution-inputs.json"
    return generation_identity(_read(output / "config.json"), _read(output / "provenance.json"),
                               _hash(freeze) if freeze.is_file() else None,
                               _read(inputs) if inputs.is_file() else None)


def _generation_logs(roots, output):
    paths = {p.resolve() for root in roots for p in Path(root).rglob("generations.jsonl")}
    by_recency = []
    for path in paths:
        if path.parent == output:
            continue
        try:
            by_recency.append((path.stat().st_mtime_ns, path))
        except FileNotFoundError:
            continue  # An older log may have been moved or removed during discovery.
    return [path for _, path in sorted(by_recency, reverse=True)]


def load_warmup_cache(output, examples, instruction, *, roots, enabled=True):
    """Return accepted summaries matching this run's exact warmup inputs.

    Logs are already flushed after each generation. Reading their warmup prefix
    makes old, failed, and still-running attempts reusable without duplicating
    text in another store. Paper runs import only training-origin draws for the
    seed instruction. A source's imported training draws can be re-exported if
    its manifest also identifies the exact text by digest.
    """
    from experiment.adapter import _summary_identity

    output = Path(output).resolve()
    config = _read(output / "config.json")
    paper = config.get("protocol") == "plus-paper"
    task_version = config.get("summary_task_version", "legacy")
    report = {"enabled": enabled, "examples": len(examples), "reused_examples": 0,
              "missing_examples": len(examples), "sources": []}
    cache = {}
    identity = _run_identity(output) if enabled else None
    if identity is None:
        report["reason"] = "disabled" if not enabled else "missing_model_or_generation_provenance"
    else:
        report["identity"] = identity
        keys = []
        wanted = {}
        for example in examples:
            fields = _summary_identity([dict(m) for m in example.history_messages], instruction, task_version)
            keys.append(fields["summary_key"])
            wanted[fields["summary_key"]] = fields["history_sha256"]
        instruction_hash = hashlib.sha256(instruction.encode()).hexdigest()
        # Prefer the most recent accepted text when recovering multiple attempts.
        for path in _generation_logs(roots, output):
            if not wanted:
                break
            try:
                if _run_identity(path.parent) != identity:
                    continue
                if paper:
                    train_ids = _read(path.parent / "split.json")["train_ids"]
                    if not isinstance(train_ids, list):
                        continue
                    source_train_ids = set(train_ids)
                log = path.open("rb")
            except (OSError, ValueError, KeyError, TypeError, AttributeError):
                continue  # Old/incomplete metadata cannot establish compatibility.
            # A cached use can itself have come from another run. Older
            # loaders did not verify asset bytes and both installed runtimes.
            # Their own fresh draws remain usable under the stronger check.
            try:
                source_report = _read(path.parent / "summary-cache.json")
                source_verified_imports = source_report.get("identity") == identity
                imported_training_draws = source_report.get("training_imports_sha256", {})
            except (OSError, ValueError, AttributeError):
                source_verified_imports = False
                imported_training_draws = {}
            reused = 0
            with log as handle:
                for line in handle:
                    # A live/crashed writer may leave a partial final record, possibly
                    # cut inside a multi-byte character; test completeness before decoding.
                    if not line.endswith(b"\n"):
                        break
                    try:
                        row = json.loads(line.decode("utf-8"))
                    except ValueError:  # Includes UnicodeDecodeError.
                        continue
                    if not isinstance(row, dict):
                        continue
                    if paper:
                        if (row.get("phase") not in _TRAINING_PHASES or not isinstance(row.get("example_id"), str)
                                or row["example_id"] not in source_train_ids):
                            continue
                    elif row.get("phase") != "warmup":
                        break
                    key = row.get("summary_key")
                    summary = row.get("summary")
                    if (row.get("schema_version") != 1 or not isinstance(key, str) or key not in wanted
                            or row.get("history_sha256") != wanted[key]
                            or row.get("instruction_sha256") != instruction_hash
                            or not isinstance(summary, str) or (not paper and not summary.strip())
                            or (not paper and len(summary.split()) > MAX_SUMMARY_WORDS)):
                        continue
                    if row.get("kind") == "summary":
                        if row.get("valid") is not True or row.get("instruction") != instruction:
                            continue
                    elif row.get("kind") == "summary_use":
                        if type(row.get("cached")) is not bool or (row["cached"] and not source_verified_imports):
                            continue
                        if paper and row["cached"] and (
                            not isinstance(imported_training_draws, dict)
                            or imported_training_draws.get(key) != hashlib.sha256(summary.encode()).hexdigest()
                        ):
                            continue
                    else:
                        continue
                    cache[key] = summary.strip()
                    del wanted[key]
                    reused += 1
                    if not wanted:
                        break
            if reused:
                report["sources"].append({"path": str(path), "reused_keys": reused})
        report["reused_examples"] = sum(key in cache for key in keys)
        report["missing_examples"] = len(keys) - report["reused_examples"]
        if paper:
            report["training_imports_sha256"] = {
                key: hashlib.sha256(summary.encode()).hexdigest() for key, summary in cache.items()
            }
    atomic_json(output / "summary-cache.json", report)
    event("summaries.cache", "Loaded saved initial-policy summaries", **{
        key: report[key] for key in ("enabled", "examples", "reused_examples", "missing_examples")
    })
    return cache
