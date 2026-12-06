"""Reject an unhealthy CoT smoke run before starting the longer comparison."""

import argparse
import json
from pathlib import Path


# Operational format-quality threshold, not an accuracy or improvement gate.
MAX_INVALID_FRACTION = 0.10


class SmokeCheckError(ValueError):
    pass


def _read(path):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError) as error:
        raise SmokeCheckError(f"Missing or invalid smoke artifact: {path}") from error


def check_smoke(output, *, reflection_minibatch_size=None):
    output = Path(output)
    if _read(output / "status.json").get("state") != "complete":
        raise SmokeCheckError("CoT smoke run is not complete")
    config = _read(output / "config.json")
    if config.get("method") != "gepa" or config.get("reflection_mode", "scratchpad") != "scratchpad":
        raise SmokeCheckError("Expected a GEPA run using CoT reflection")
    minibatch_size = config.get("reflection_minibatch_size", 1)
    if type(minibatch_size) is not int or minibatch_size < 1:
        raise SmokeCheckError("Invalid reflection minibatch size in smoke config")
    if reflection_minibatch_size is not None and minibatch_size != reflection_minibatch_size:
        raise SmokeCheckError("CoT smoke reflection minibatch size differs from the requested comparison")
    rounds = _read(output / "metrics.json").get("rounds", [])
    if not rounds or len(rounds) != config.get("rounds"):
        raise SmokeCheckError("CoT smoke metrics have incomplete rounds")
    valid = invalid = 0
    for row in rounds:
        search = row.get("search", {})
        counts = [search.get("valid_proposals"), search.get("invalid_proposals")]
        if any(type(value) is not int or value < 0 for value in counts):
            raise SmokeCheckError("CoT smoke metrics have invalid proposal counts")
        valid += counts[0]
        invalid += counts[1]
    try:
        events = [json.loads(line) for line in (output / "events.jsonl").read_text().splitlines() if line.strip()]
    except (OSError, ValueError) as error:
        raise SmokeCheckError("Missing or invalid CoT smoke generation events") from error
    if any(row.get("stage") in {"gepa.summary_rejection", "gepa.instruction_rejection"} for row in events):
        raise SmokeCheckError("CoT smoke rejected a candidate for an unusable summary; inspect its raw output before launching the full comparison")
    reflections = [row for row in events if row.get("generation_kind") == "reflection" and "generated_tokens" in row]
    if not reflections:
        raise SmokeCheckError("CoT smoke run has no real reflection generations")
    if any(row.get("ended_with_eos") is not True or row.get("output_capped") is not False
           or row["generated_tokens"] <= 0 for row in reflections):
        raise SmokeCheckError("CoT smoke has an empty, capped, or non-EOS reflection")
    if valid < 1:
        raise SmokeCheckError("CoT smoke produced no valid proposals")
    total = valid + invalid
    if len(reflections) != total:
        raise SmokeCheckError("CoT smoke reflection and proposal counts differ")
    if minibatch_size > 1:
        feedback = [row for row in events if row.get("stage") == "reflection.feedback"]
        if len(feedback) != len(reflections) or any(
            row.get("examples") != minibatch_size
            or not isinstance(row.get("example_ids"), list)
            or len(row["example_ids"]) != minibatch_size
            or any(not isinstance(identity, str) for identity in row["example_ids"])
            or len(set(row["example_ids"])) != minibatch_size
            for row in feedback
        ):
            raise SmokeCheckError("CoT smoke did not use the requested number of distinct training rows in every reflection")
    fraction = invalid / total
    summary = (f"{valid} valid / {invalid} invalid proposals; {fraction:.1%} invalid "
               f"(maximum {MAX_INVALID_FRACTION:.0%}); {len(reflections)} completed reflections")
    if fraction > MAX_INVALID_FRACTION:
        raise SmokeCheckError(summary + ". This smoke result is not suitable for launching the full comparison.")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="Completed CoT smoke output directory")
    parser.add_argument("--reflection-minibatch-size", type=int, help="Expected examples per reflection")
    args = parser.parse_args()
    try:
        summary = check_smoke(args.output, reflection_minibatch_size=args.reflection_minibatch_size)
    except SmokeCheckError as error:
        parser.exit(1, f"CoT smoke quality check failed: {error}\n")
    print(f"CoT smoke quality check passed: {summary}", flush=True)


if __name__ == "__main__":
    main()
