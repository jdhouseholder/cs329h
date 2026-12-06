"""Compare frozen generation engines on saved training histories, without training."""

import argparse
from contextlib import ExitStack
import gc
import json
import os
from pathlib import Path
import time

from experiment.inference import add_arguments, overrides
from experiment.progress import monitor_run
from experiment.run import prepare, write_json


def verify_training_split(source, output):
    saved_split = json.loads((source / "split.json").read_text())
    prepared_split = json.loads((output / "split.json").read_text())
    for key in ("train_source_sha256", "train_ids"):
        if prepared_split[key] != saved_split[key]:
            raise ValueError(f"Benchmark training inputs differ from the saved run: {key}")
    if saved_split.get("history", {}).get("sha256") != prepared_split.get("history", {}).get("sha256"):
        raise ValueError("Benchmark history bundle differs from the saved run")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from-run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="New benchmark directory.")
    parser.add_argument("--examples", type=int, default=32)
    parser.add_argument("--backends", nargs="+", choices=("transformers", "vllm"), default=["transformers", "vllm"])
    add_arguments(parser, inherit=True, include_backend=False)
    args = parser.parse_args()
    if args.examples < 1:
        parser.error("--examples must be positive")
    if len(args.backends) != len(set(args.backends)):
        parser.error("--backends must be distinct")
    source = args.from_run.resolve()
    config = json.loads((source / "config.json").read_text())
    config.update(overrides(args))
    config["prompt0"] = str(source / "seed-instruction.txt")
    if config.get("deterministic", True):
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    if config.get("history_bundle"):
        config["history_bundle"] = str(source / "history-bundle.json")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    instruction = (source / "seed-instruction.txt").read_text().strip()
    import torch
    from experiment.adapter import SummaryAdapter, _summary_identity
    from experiment.models import load_frozen_lm

    torch.manual_seed(config["seed"])
    torch.use_deterministic_algorithms(config.get("deterministic", True))
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = config.get("deterministic", True)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    write_json(output / "config.json", dict(config, benchmark_examples=args.examples,
                                            benchmark_backends=args.backends, source_run=str(source)))

    results, summaries = {}, {}
    with monitor_run(output):
        train, _, _, _ = prepare(argparse.Namespace(**config), output)
        verify_training_split(source, output)
        unique = {}
        for row in train:
            key = _summary_identity(list(row.history_messages), instruction)["summary_key"]
            unique.setdefault(key, row)
        rows = list(unique.values())[:args.examples + 1]
        if len(rows) < 2:
            raise ValueError("Benchmark needs at least two distinct histories")
        # One excluded history warms kernels; timed histories are new requests.
        warmup, rows = rows[0], rows[1:]
        for name in args.backends:
            directory = output / name
            directory.mkdir()
            started = time.monotonic()
            with ExitStack() as resources, monitor_run(directory):
                lm = load_frozen_lm(dict(config, generation_backend=name), output=directory)
                if hasattr(lm, "close"):
                    resources.callback(lm.close)
                startup = time.monotonic() - started
                lm.summarize(warmup.history_messages, instruction)
                adapter = SummaryAdapter(lm, None)
                started = time.monotonic()
                summaries[name] = list(adapter.summarize_examples(rows, instruction))
                elapsed = time.monotonic() - started
                results[name] = {"examples": len(rows), "seconds": elapsed,
                                 "summaries_per_second": len(rows) / elapsed, "startup_seconds": startup,
                                 "runtime": getattr(lm, "backend_metadata", {"backend": name})}
                write_json(directory / "summaries.json", [
                    {"example_id": row.example_id, "summary": summary}
                    for row, summary in zip(rows, summaries[name], strict=True)
                ])
            del adapter, lm
            gc.collect()
            torch.cuda.empty_cache()
            write_json(output / "results.json", results)
        if "transformers" in results and "vllm" in results:
            results["comparison"] = {
                "speedup": results["transformers"]["seconds"] / results["vllm"]["seconds"],
                "identical_normalized_summaries": sum(a == b for a, b in zip(
                    summaries["transformers"], summaries["vllm"], strict=True)),
                "examples": len(rows),
            }
        write_json(output / "results.json", results)
        print(json.dumps(results, indent=2), flush=True)


if __name__ == "__main__":
    main()
