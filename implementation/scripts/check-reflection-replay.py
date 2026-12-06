#!/usr/bin/env python3
"""Check revised reflection on saved feedback; no reward model or training."""

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import random
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("HF_HOME", str(ROOT / ".cache/huggingface"))
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

from gepa.strategies.instruction_proposal import InstructionProposalSignature, parse_proposal

from experiment.adapter import default_reflection_template
from experiment.data import load_examples
from experiment.generations import generation_context, generation_log
from experiment.models import load_frozen_lm


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--samples", type=int, default=6)
    parser.add_argument("--histories", type=int, default=24)
    args = parser.parse_args()
    if args.samples < 1 or args.histories < 1:
        parser.error("Sample and history counts must be positive")
    old_template = (args.source / "reflection-template.txt").read_text().strip()
    pattern = re.escape(old_template).replace(re.escape("<curr_param>"), "(?P<policy>.*?)")
    pattern = pattern.replace(re.escape("<side_info>"), "(?P<feedback>.*?)")
    samples = {}
    with (args.source / "generations.jsonl").open() as handle:
        for line in handle:
            record = json.loads(line)
            if record["kind"] != "reflection" or record["round"] in samples:
                continue
            prompt = record["input_messages"][-1]["content"]
            match = re.fullmatch(pattern, prompt.strip(), re.DOTALL)
            if match is None:
                raise ValueError("Saved reflection does not match its saved template")
            samples[record["round"]] = (match["policy"], match["feedback"])
            if len(samples) == args.samples:
                break
    if len(samples) != args.samples:
        raise ValueError("Not enough saved reflection examples")
    config = json.loads((args.source / "config.json").read_text())
    template = default_reflection_template(config.get("protocol", "development"),
                                           config.get("summary_task_version", "legacy"))
    seed = (args.source / "seed-instruction.txt").read_text().removesuffix("\n")
    rows = load_examples(ROOT / "data/upstream/data" / config["dataset"] / "train.jsonl", config["dataset"])
    rows = random.Random(42).sample(rows, args.histories)
    args.output.mkdir(parents=True, exist_ok=False)
    report = {"source": str(args.source.resolve()), "history_ids": [r.example_id for r in rows], "proposals": []}
    (args.output / "reflection-template.txt").write_text(template)
    with generation_log(args.output):
        lm = load_frozen_lm(config, output=args.output)
        try:
            def summarize(policy):
                histories = [row.history_messages for row in rows]
                if hasattr(lm, "summarize_batch"):
                    summaries = lm.summarize_batch(histories, policy, contexts=[{"example_id": r.example_id} for r in rows])
                else:
                    summaries = [lm.summarize(history, policy) for history in histories]
                if any(not isinstance(text, str) for text in summaries):
                    raise ValueError("Diagnostic produced an invalid summary")
                normalized = [re.sub(r"\s+", " ", text.strip().lstrip(".").strip()) for text in summaries]
                return {"unique_summaries": len(set(normalized)),
                        "largest_identical_group": Counter(normalized).most_common(1)[0][1],
                        "summaries": summaries}

            with generation_context(phase="diagnostic_seed"):
                report["seed"] = summarize(seed)
            for index, (old_round, (parent, feedback)) in enumerate(samples.items()):
                prompt = template.replace("<curr_param>", parent).replace("<side_info>", feedback)
                with generation_context(phase="diagnostic_reflection", round=index):
                    result = lm(prompt)
                    policy = parse_proposal(InstructionProposalSignature, result).text or ""
                    proposal = {"source_round": old_round, "parent": parent, "valid": bool(policy), "policy": policy}
                    if policy:
                        proposal.update(summarize(policy))
                    report["proposals"].append(proposal)
                    print(json.dumps({key: value for key, value in proposal.items() if key != "summaries"}), flush=True)
                    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
        finally:
            if hasattr(lm, "close"):
                lm.close()
    print(f"Diagnostic complete: {args.output / 'report.json'}", flush=True)


if __name__ == "__main__":
    main()
