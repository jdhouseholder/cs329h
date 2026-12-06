#!/usr/bin/env python3
"""Benchmark staged GEPA summary requests on any one GPU, with no RM training.

On small, after its driver works:
  cd ~/cs329h-vllm-benchmark
  .venv/bin/python benchmark-small-vllm.py

Each scheduler configuration gets a fresh process/cache and an excluded warmup.
The requests contain exact token IDs exported from the active run's training
histories, so neither the tokenizer nor the data split can silently change.
"""

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import signal
import statistics
import subprocess
import sys
import time


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")


def file_hash(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def load_requests(path, model):
    packet = json.loads(path.read_text())
    if packet.get("schema_version") != 1:
        raise ValueError("Unsupported requests file")
    if file_hash(model / "config.json") != packet["model_config_sha256"]:
        raise ValueError("Model configuration differs from the source run")
    rows = [packet["warmup"], *packet["examples"]]
    if not packet["examples"]:
        raise ValueError("No timed examples")
    ids = [row["example_id"] for row in rows]
    prompts = [tuple(row["prompt_token_ids"]) for row in rows]
    if len(set(ids)) != len(ids) or len(set(prompts)) != len(prompts):
        raise ValueError("Warmup and timed requests must have distinct IDs and prompts")
    for prompt in prompts:
        if not prompt or any(type(token) is not int or token < 0 for token in prompt):
            raise ValueError("Invalid prompt token IDs")
        if (len(prompt) > packet["max_input_tokens"]
                or len(prompt) + packet["max_new_tokens"] > packet["max_model_len"]):
            raise ValueError("A saved request exceeds the source run's context budget")
    if not list(model.glob("*.safetensors")):
        raise ValueError("Model weights have not been copied")
    # Detect incomplete transfers without scanning six GB on every launch.
    for name, size in packet["model_files"].items():
        target = model / name
        if not target.is_file() or target.stat().st_size != size:
            raise ValueError(f"Missing or incomplete model file: {target}")
    return packet


def generate(engine, parameters, rows):
    return engine.generate(
        [{"prompt_token_ids": row["prompt_token_ids"]} for row in rows],
        [parameters[row["example_id"]] for row in rows], use_tqdm=False,
    )


def timed_generation(engine, parameters, packet, batch_size):
    # Never count startup/warmup or repeat the same prompt for a cache-hit speedup.
    generate(engine, parameters, [packet["warmup"]])
    outputs = []
    started = time.perf_counter()
    for offset in range(0, len(packet["examples"]), batch_size):
        rows = packet["examples"][offset:offset + batch_size]
        batch = generate(engine, parameters, rows)
        if len(batch) != len(rows):
            raise RuntimeError("vLLM returned the wrong number of outputs")
        outputs.extend(batch)
    return outputs, time.perf_counter() - started


def repeated_generation(engine, parameters, packet, submission_size, trials):
    timings = []
    for _ in range(trials):
        # V1 in the pinned vLLM 0.11 returns None on success, despite the
        # entrypoint's bool annotation; V0 can explicitly return False.
        if engine.reset_prefix_cache() is False:
            raise RuntimeError("Could not clear prefix cache between benchmark trials")
        outputs, seconds = timed_generation(engine, parameters, packet, submission_size)
        timings.append(seconds)
    return outputs, timings


def single_batch(args, packet):
    # Set before importing torch/vLLM; keep the benchmark on the requested GPU.
    os.environ.update(
        CUDA_VISIBLE_DEVICES=str(args.gpu), HF_HUB_OFFLINE="1",
        VLLM_NO_USAGE_STATS="1", VLLM_WORKER_MULTIPROC_METHOD="spawn",
        TOKENIZERS_PARALLELISM="false",
    )
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    tokenizer = AutoTokenizer.from_pretrained(str(args.model), local_files_only=True)
    started = time.perf_counter()
    decoding = packet.get("decoding", {})
    engine_generation_config = "vllm"
    if "eos_token_id" in decoding:
        # The engine otherwise unions the model's extra EOS IDs into requests.
        directory = args.output / "generation-config"
        directory.mkdir(exist_ok=True)
        write_json(directory / "generation_config.json", {"eos_token_id": decoding["eos_token_id"]})
        engine_generation_config = str(directory)
    engine = LLM(
        model=str(args.model), tokenizer=str(args.model), dtype="bfloat16",
        seed=packet["seed"], gpu_memory_utilization=args.memory_fraction,
        max_model_len=packet["max_model_len"], max_num_seqs=args.single_batch,
        max_num_batched_tokens=args.token_budget, enable_prefix_caching=True,
        enable_chunked_prefill=True, generation_config=engine_generation_config, skip_tokenizer_init=True,
        disable_log_stats=False, quantization=args.quantization,
    )
    startup = time.perf_counter() - started
    sampling = packet.get("sampling", {"temperature": 0.0, "top_p": 1.0, "top_k": -1})
    parameters = {
        row["example_id"]: SamplingParams(
            **sampling, seed=row.get("sampling_seed"), repetition_penalty=decoding.get("repetition_penalty", 1.0),
            min_tokens=decoding.get("min_new_tokens", 0), max_tokens=packet["max_new_tokens"],
            stop_token_ids=packet["eos_token_ids"], detokenize=False,
        )
        for row in [packet["warmup"], *packet["examples"]]
    }
    submission_size = args.submission_size or args.single_batch
    outputs, trials = repeated_generation(engine, parameters, packet, submission_size, args.trials)
    seconds = statistics.median(trials)
    records = []
    for row, result in zip(packet["examples"], outputs, strict=True):
        completion = result.outputs[0]
        tokens = list(completion.token_ids)
        eos = bool(tokens and tokens[-1] in packet["eos_token_ids"])
        capped = len(tokens) == packet["max_new_tokens"] and not eos
        decoded = tokens[:-1] if packet.get("plus_actor_postprocessing") and capped else tokens
        raw = tokenizer.decode(decoded, skip_special_tokens=True)
        reference = row.get("reference_raw_output")
        records.append({
            "example_id": row["example_id"], "input_tokens": len(row["prompt_token_ids"]),
            "output_tokens": len(tokens), "token_ids": tokens, "raw_output": raw,
            "finish_reason": completion.finish_reason,
            "ended_with_eos": eos,
            "matches_source_text": None if reference is None else raw == reference,
        })
    result = {
        "state": "complete", "batch_size": args.single_batch,
        "submission_size": submission_size, "max_num_seqs": args.single_batch,
        "max_num_batched_tokens": args.token_budget, "quantization": args.quantization,
        "examples": len(records), "seconds": seconds,
        "trial_seconds": trials, "median_seconds": seconds,
        "summaries_per_second": len(records) / seconds, "startup_seconds": startup,
        "input_tokens": sum(row["input_tokens"] for row in records),
        "input_tokens_per_second": sum(row["input_tokens"] for row in records) / seconds,
        "cached_tokens_last_trial": sum(result.num_cached_tokens or 0 for result in outputs),
        "output_tokens": sum(row["output_tokens"] for row in records),
        "output_tokens_per_second": sum(row["output_tokens"] for row in records) / seconds,
        "capped_outputs": sum(row["finish_reason"] == "length" for row in records),
        "outputs_without_eos": sum(not row["ended_with_eos"] for row in records),
        "source_text_comparisons": sum(row["matches_source_text"] is not None for row in records),
        "identical_source_texts": sum(row["matches_source_text"] is True for row in records),
        "memory_fraction": args.memory_fraction, "sampling": sampling, "decoding": decoding,
        "versions": {name: importlib.metadata.version(name) for name in ("vllm", "torch", "transformers")},
        "metrics": {metric.name: metric.value for metric in engine.get_metrics()
                    if hasattr(metric, "value") and any(key in metric.name for key in ("preempt", "prefix_cache"))},
    }
    write_json(args.output / "generations.json", records)
    write_json(args.output / "result.json", result)


def stop_process_group(process):
    # Only terminate the subprocess group created for this benchmark.
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        process.wait(timeout=10)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        process.wait()


def benchmark(args, packet):
    probe = subprocess.run([
        "nvidia-smi", f"--id={args.gpu}",
        "--query-gpu=name,driver_version,memory.total,memory.used,utilization.gpu",
        "--format=csv,noheader",
    ], text=True, capture_output=True)
    if probe.returncode:
        raise RuntimeError("NVIDIA driver is unavailable. Reboot/fix the driver, then rerun.\n"
                           + probe.stdout + probe.stderr)
    gpu_fields = probe.stdout.strip().split(",")
    total_mib, used_mib = (float(field.strip().split()[0]) for field in gpu_fields[-3:-1])
    if total_mib - used_mib < total_mib * args.memory_fraction:
        raise RuntimeError(f"GPU has only {(total_mib - used_mib) / 1024:.2f} GiB free; "
                           f"this benchmark needs at least {total_mib * args.memory_fraction / 1024:.2f} GiB. "
                           "Pausing another process does not release its VRAM.")
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "gpu.txt").write_text(probe.stdout)
    report = {
        "gpu": probe.stdout.strip(), "requests_sha256": file_hash(args.requests),
        "model_revision": packet["model_revision"], "source_run": packet["source_run"],
        "source_reference": packet.get("source_reference"), "batches": [],
        "timing": "Generation only; startup, one distinct warmup, and output decoding excluded.",
        "comparison_note": "Source timings are from the saved live run, not a controlled two-GPU benchmark.",
    }
    cases = args.cases or [(size, size, args.token_budget) for size in args.batch_sizes]
    for submission, size, tokens in cases:
        directory = args.output / f"queue-{submission}-seqs-{size}-tokens-{tokens}"
        directory.mkdir()
        print(f"Benchmarking queue={submission}, sequences={size}, tokens={tokens}; "
              f"log: {directory / 'run.log'}", flush=True)
        command = [
            sys.executable, str(Path(__file__).resolve()), "--single-batch", str(size),
            "--model", str(args.model), "--requests", str(args.requests),
            "--output", str(directory), "--gpu", str(args.gpu),
            "--memory-fraction", str(args.memory_fraction),
            "--submission-size", str(submission), "--token-budget", str(tokens),
            "--trials", str(args.trials),
        ]
        if args.quantization:
            command.extend(("--quantization", args.quantization))
        with (directory / "memory-mib.csv").open("w") as memory, (directory / "run.log").open("w") as log:
            monitor = subprocess.Popen([
                "nvidia-smi", f"--id={args.gpu}", "--query-gpu=memory.used",
                "--format=csv,noheader,nounits", "--loop-ms=250",
            ], stdout=memory, stderr=log, start_new_session=True)
            child = None
            try:
                child = subprocess.Popen(command, stdout=log, stderr=log, start_new_session=True)
                try:
                    code = child.wait(timeout=args.timeout)
                except subprocess.TimeoutExpired:
                    print(f"  Timed out after {args.timeout}s", flush=True)
                    code = 124
            finally:
                if child is not None:
                    stop_process_group(child)
                stop_process_group(monitor)
        samples = [int(line.strip()) for line in (directory / "memory-mib.csv").read_text().splitlines()
                   if line.strip().isdigit()]
        result_file = directory / "result.json"
        if code == 0 and result_file.exists():
            result = json.loads(result_file.read_text())
            result["peak_device_memory_mib"] = max(samples) if samples else None
            write_json(result_file, result)
            peak = "unknown" if not samples else f"{max(samples) / 1024:.2f} GiB"
            print(f"  {result['summaries_per_second']:.3f} summaries/s; peak device VRAM {peak}; "
                  f"{result['capped_outputs']} capped outputs", flush=True)
        else:
            result = {"state": "failed", "batch_size": size, "exit_code": code,
                      "submission_size": submission, "max_num_seqs": size,
                      "max_num_batched_tokens": tokens, "quantization": args.quantization,
                      "log": str(directory / "run.log")}
            print(f"  Failed; see {directory / 'run.log'}", flush=True)
        report["batches"].append(result)
        write_json(args.output / "results.json", report)
    print(f"Results: {args.output / 'results.json'}", flush=True)
    return 0 if any(row["state"] == "complete" for row in report["batches"]) else 1


def parse_case(value):
    try:
        queue, sequences, tokens = map(int, value.split(":"))
    except ValueError as error:
        raise argparse.ArgumentTypeError("Use QUEUE:SEQUENCES:TOKENS, e.g. 64:8:16384") from error
    if min(queue, sequences, tokens) < 1 or tokens < sequences:
        raise argparse.ArgumentTypeError("Use positive limits and at least one token per active sequence")
    return queue, sequences, tokens


def main():
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", type=Path, default=root / "model")
    parser.add_argument("--requests", type=Path, default=root / "requests.json")
    parser.add_argument("--batch-sizes", nargs="+", type=int, default=[1, 2, 4])
    parser.add_argument("--cases", nargs="+", type=parse_case,
                        help="Independent QUEUE:SEQUENCES:TOKENS configurations; overrides --batch-sizes.")
    parser.add_argument("--token-budget", type=int, default=8192)
    parser.add_argument("--trials", type=int, default=1, help="Repeated timings with prefix cache cleared each time.")
    parser.add_argument("--timeout", type=int, default=300, help="Maximum seconds per configuration.")
    parser.add_argument("--quantization", choices=("fp8",), help="Optional FP8 experiment; BF16 is the default.")
    parser.add_argument("--memory-fraction", type=float, default=0.85)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--check-only", action="store_true", help="Validate staged inputs without loading CUDA or model weights.")
    parser.add_argument("--single-batch", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--submission-size", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if (any(size < 1 for size in args.batch_sizes) or len(set(args.batch_sizes)) != len(args.batch_sizes)
            or not 0 < args.memory_fraction < 1 or args.gpu < 0
            or min(args.trials, args.timeout, args.token_budget) < 1
            or (args.cases is not None and len(set(args.cases)) != len(args.cases))
            or (args.submission_size is not None and args.submission_size < 1)
            or (args.single_batch is not None and not 0 < args.single_batch <= args.token_budget)):
        parser.error("Use distinct positive batch sizes, a nonnegative GPU index, and memory fraction between 0 and 1.")
    args.model, args.requests = args.model.expanduser().resolve(), args.requests.expanduser().resolve()
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    args.output = (args.output or root / "results" / timestamp).expanduser().resolve()
    try:
        packet = load_requests(args.requests, args.model)
        if args.check_only:
            print(f"Ready: {len(packet['examples'])} timed training histories + 1 warmup; "
                  f"model revision {packet['model_revision']}; no GPU work performed.")
            return 0
        if args.single_batch is not None:
            single_batch(args, packet)
            return 0
        return benchmark(args, packet)
    except (OSError, ValueError, RuntimeError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
