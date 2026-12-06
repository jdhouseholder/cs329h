"""Reflection settings and the boundary between scratch work and a candidate policy."""

import json
from pathlib import Path
import re

LEGACY_POLICY_PARSER = "legacy-v1"
PAPER_POLICY_PARSER = "explicit-boundaries-v2"

_FINAL_POLICY_LABEL = re.compile(
    r"\A(?:#{1,6}[ \t]+)?(?:\*\*|__)?Final[ \t]+policy(?:\*\*|__)?[ \t]*"
    r"(?::[ \t]*(?:\*\*|__)?[ \t]*|(?=\r?\n|\Z))",
    re.IGNORECASE,
)
_POLICY_LABEL = re.compile(
    r"(?im)^[ \t]*(?:#{1,6}[ \t]+)?(?:\*\*|__)?Final[ \t]+policy(?P<instructions>[ \t]+instructions)?"
    r"(?:\*\*|__)?[ \t]*"
    r"(?::[ \t]*(?:\*\*|__)?[ \t]*|(?=[ \t]*$))",
)
_POLICY_FENCE = re.compile(
    r"^[ \t]*(?P<fence>`{3,}|~{3,})[^\n]*\n(?P<policy>.*?)^[ \t]*(?P=fence)[ \t]*(?:\r?\n|\Z)",
    re.MULTILINE | re.DOTALL,
)
_FENCE_LINE = re.compile(r"^[ \t]*(?:`{3,}|~{3,})[^\n]*$", re.MULTILINE)


def resolve_reflection_settings(args, output):
    """Resolve CoT settings without silently changing a saved legacy experiment."""
    # Consume the retired field when reading an older config, without saving it
    # into new runs or silently switching an explicit no-CoT experiment.
    if vars(args).pop("reflection_mode", "scratchpad") not in (None, "scratchpad"):
        raise ValueError("GEPA supports only CoT reflection; no-CoT reflection has been retired.")
    tokens = getattr(args, "reflection_tokens", None)
    minibatch_size = getattr(args, "reflection_minibatch_size", None)
    plan_path = output.parent / "plan.json"
    if plan_path.is_file():
        plan = json.loads(plan_path.read_text())
        for spec in plan.get("runs", []):
            config = spec.get("config", {})
            if config.get("output") and Path(config["output"]).resolve() == output:
                if (getattr(args, "method", config.get("method")) == "gepa"
                        and config.get("reflection_mode", "scratchpad") != "scratchpad"):
                    raise ValueError("This saved GEPA plan uses retired no-CoT reflection. Start a new CoT run.")
                if tokens is None:
                    tokens = config.get("reflection_tokens")
                if minibatch_size is None:
                    minibatch_size = config.get("reflection_minibatch_size", 1)
                break
    args.reflection_tokens = tokens if tokens is not None else 2048
    if args.reflection_tokens < 1:
        raise ValueError("Reflection token budget must be positive")
    args.reflection_minibatch_size = 1 if minibatch_size is None else minibatch_size
    if type(args.reflection_minibatch_size) is not int or args.reflection_minibatch_size < 1:
        raise ValueError("Reflection minibatch size must be a positive integer")


def final_policy_block(raw, *, require_fence=False, explicit_boundaries=False):
    """Extract one proposal. Paper searches skip ambiguous instructions/examples."""
    blocks = list(_POLICY_FENCE.finditer(raw))
    labels = [label for label in _POLICY_LABEL.finditer(raw)
              if (explicit_boundaries or not label["instructions"])
              and not any(block.start() <= label.start() < block.end() for block in blocks)]
    if labels:
        # A competing "Final Policy Instructions" section makes a later final
        # label ambiguous. On its own it is not the requested delimiter.
        if labels[-1]["instructions"]:
            return None
        # A later prose label must not replace an already complete proposal.
        for previous, following in zip(labels, labels[1:]):
            if explicit_boundaries and raw[previous.end():following.start()].strip():
                return None
            if any(previous.end() <= block.start() < following.start() for block in blocks):
                return None
        body = raw[labels[-1].end():].strip()
    else:
        body = raw.strip() if explicit_boundaries else raw
    final_blocks = list(_POLICY_FENCE.finditer(body))
    if len(final_blocks) > 1:
        return None
    # Equal nested delimiters can look like two blocks or leave an unmatched
    # delimiter. Neither should silently truncate the intended instructions.
    if any(not any(block.start() <= fence.start() < block.end() for block in final_blocks)
           for fence in _FENCE_LINE.finditer(body)):
        return None
    if final_blocks:
        block = final_blocks[0]
        # Picking a block embedded after instructions would discard the actual
        # procedure and send only an example to GEPA. Without a label, accept
        # a fence only when it encloses the entire response.
        if explicit_boundaries:
            # A shorter closing delimiter cannot close a longer opening run.
            if body[block.end("fence")] == block["fence"][0]:
                return None
            if block.start() or (not labels and body[block.end():].strip()):
                return None
        policy = block.group("policy").strip()
    elif labels and not require_fence:
        # A final label just after a closed block can introduce commentary on
        # that block. Neither text has an unambiguous claim to be the policy.
        if explicit_boundaries and blocks and not raw[blocks[-1].end():labels[-1].start()].strip():
            return None
        policy = body
    else:
        return None
    while _FINAL_POLICY_LABEL.match(policy):
        policy = _FINAL_POLICY_LABEL.sub("", policy, count=1).strip()
    if not policy:
        return None
    # A longer outer fence preserves example blocks within the candidate.
    longest = max((len(match.group()) for match in re.finditer(r"`+", policy)), default=0)
    fence = "`" * max(3, longest + 1)
    return fence + "\n" + policy + "\n" + fence
