#!/usr/bin/env python3
"""Export exact training-history token IDs for benchmark-small-vllm.py, on CPU.

Run with implementation/.venv/bin/python. Only the saved model tokenizer is
loaded; the active experiment and its artifacts are read without modification.
"""

import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("HF_HOME", str(ROOT / ".cache/huggingface"))
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"


def file_hash(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from-run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--examples", type=int, default=32)
    args = parser.parse_args()
    if args.examples < 1:
        parser.error("--examples must be positive")
    source = args.from_run.resolve()
    config = json.loads((source / "config.json").read_text())
    split = json.loads((source / "split.json").read_text())
    provenance = json.loads((source / "provenance.json").read_text())
    instruction = (source / "seed-instruction.txt").read_text().strip()
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer
    from experiment.data import load_examples
    from experiment.history import saved_history_bundle
    from experiment.inference import prompt_seed, summary_sampling
    from experiment.summary import build_plus_summary_messages, build_summary_messages

    if file_hash(ROOT / "experiment/summary.py") != provenance["experiment_source_sha256"]["summary.py"]:
        raise ValueError("Summary rendering code changed since the source run")
    revision = provenance["models"]["summarizer_revision"]
    model = Path(snapshot_download(config["summarizer"], revision=revision, local_files_only=True))
    tokenizer = AutoTokenizer.from_pretrained(str(model), local_files_only=True)
    model_config = json.loads((model / "config.json").read_text())
    generation = json.loads((model / "generation_config.json").read_text())
    train_path = ROOT / "data/upstream/data" / config["dataset"] / "train.jsonl"
    if file_hash(train_path) != split["train_source_sha256"]:
        raise ValueError("Training data changed since the source run")
    train = {row.example_id: row for row in load_examples(train_path, config["dataset"])}
    bundle = saved_history_bundle(source, split)
    if bundle is not None:
        bundle.verify_run(argparse.Namespace(**config), split, instruction)
    paper = config.get("protocol") == "plus-paper"
    sampling = summary_sampling(config)
    rows, seen = [], set()
    for example_id in split["train_ids"]:
        example = train[example_id]
        if bundle is not None:
            example = bundle.apply([example])[0]
        if example.history in seen:
            continue
        seen.add(example.history)
        messages = (build_plus_summary_messages(example.history_messages, instruction,
                                                config.get("summary_task_version", "legacy"))
                    if paper else build_summary_messages(example.history_messages, instruction))
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        ids = tokenizer(text, add_special_tokens=False, truncation=False)["input_ids"]
        rows.append({"example_id": example_id, "prompt_token_ids": ids,
                     "sampling_seed": prompt_seed(config["seed"], ids) if sampling["temperature"] > 0 else None})
        if len(rows) == args.examples + 1:
            break
    if len(rows) != args.examples + 1:
        raise ValueError("Not enough distinct training histories for warmup plus timed requests")

    references = {}
    wanted = {row["example_id"] for row in rows[1:]}
    log = source / "generations.jsonl"
    if log.exists():
        with log.open() as handle:
            for line in handle:
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    break  # The live run may be writing its final line.
                if (record.get("kind") == "summary" and record.get("phase") == "warmup"
                        and record.get("example_id") in wanted and record.get("instruction") == instruction):
                    references.setdefault(record["example_id"], record)
                if len(references) == len(wanted):
                    break
    for row in rows[1:]:
        reference = references.get(row["example_id"])
        if reference is not None:
            if reference["input_tokens"] != len(row["prompt_token_ids"]):
                raise ValueError(f"Token count differs from the live run: {row['example_id']}")
            row["reference_raw_output"] = reference["raw_output"]
    seconds = sum(row["generation_seconds"] for row in references.values())
    # Historical paper runs can predate the PLUS decoding correction. Use the
    # runtime's effective settings when present, as captured by the source run.
    decoding = provenance.get("generation", {}).get("summary_decoding", {})
    eos = decoding.get("eos_token_id", generation.get("eos_token_id", tokenizer.eos_token_id))
    packet = {
        "schema_version": 1, "source_run": str(source), "dataset": config["dataset"],
        "source_config_sha256": file_hash(source / "config.json"),
        "source_split_sha256": file_hash(source / "split.json"),
        "model_revision": revision, "model_source": str(model),
        "model_config_sha256": file_hash(model / "config.json"),
        "model_files": {str(path.relative_to(model)): path.stat().st_size
                        for path in sorted(model.rglob("*")) if path.is_file()},
        "tokenizer_transformers_version": importlib.metadata.version("transformers"),
        "seed": config["seed"], "max_input_tokens": config["max_input_tokens"],
        "max_model_len": min(model_config["max_position_embeddings"], config["max_input_tokens"]
                             + max(config["summary_tokens"], config["reflection_tokens"])),
        "max_new_tokens": config["summary_tokens"], "sampling": sampling, "decoding": decoding,
        "plus_actor_postprocessing": config.get("plus_actor_postprocessing", False),
        "eos_token_ids": eos if isinstance(eos, list) else [eos],
        "warmup": rows[0], "examples": rows[1:],
        "source_reference": {
            "examples": len(references), "generation_seconds": seconds,
            "summaries_per_second": len(references) / seconds if seconds else None,
            "generation_backend": config["generation_backend"],
            "batch_size": config["summary_batch_size"],
            "timing": "Amortized live-run generation timings for these exact histories; not a fresh benchmark.",
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as handle:
        json.dump(packet, handle)
        handle.write("\n")
    print(f"Exported {args.examples} timed histories + 1 warmup to {args.output}")
    print(f"Copy model snapshot: {model}")


if __name__ == "__main__":
    main()
