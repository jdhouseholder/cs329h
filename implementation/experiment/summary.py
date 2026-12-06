"""Fixed summary protocol shared by the seed and GEPA extraction policies."""

from copy import deepcopy
import re

from experiment.progress import event
from experiment.generations import generation_details


MAX_SUMMARY_WORDS = 49
SUMMARY_TASK_VERSIONS = ("legacy", "fixed-v1", "fixed-100-v1", "fixed-prism-v1")

PLUS_GUIDANCE_PREFIX = "Preference-extraction guidance:\n"
PLUS_SUMMARY_TASK = """Based on this information, provide a short summary of the user's preferences to guide how the AI assistant should respond in future conversations.
Do not answer or continue the historical requests.
Do not focus on the topics of specific conversations.
Keep your summary concise—under 50 words.
Start your response with ##Summary."""
PLUS_SEED_GUIDANCE = (
    "Reflect on the user's past chosen and rejected responses, and what the user preferred about the chosen responses."
)
# Guidance sentences from the closing instruction of PRISM's released histories,
# which also request under 100 words.
PRISM_SEED_GUIDANCE = (
    "People’s preferences typically vary along dimensions, including verbosity, diversity, and language fluency. "
    "Focus on the preferences revealed through past conversation examples."
)


def summary_word_limit(summary_task_version):
    if summary_task_version not in SUMMARY_TASK_VERSIONS:
        raise ValueError(f"Unknown summary task version: {summary_task_version}")
    return 100 if summary_task_version in {"fixed-100-v1", "fixed-prism-v1"} else 50


def seed_guidance(summary_task_version):
    """Initial editable guidance for a fixed summary task when no prompt0 is supplied."""
    if summary_task_version not in SUMMARY_TASK_VERSIONS or summary_task_version == "legacy":
        raise ValueError(f"No fixed-task seed guidance for {summary_task_version}")
    return PRISM_SEED_GUIDANCE if summary_task_version == "fixed-prism-v1" else PLUS_SEED_GUIDANCE


def render_plus_instruction(instruction, summary_task_version="legacy"):
    """Only extraction guidance is editable in new runs; old configs replay verbatim."""
    if summary_task_version == "legacy":
        return instruction
    limit = summary_word_limit(summary_task_version)
    task = PLUS_SUMMARY_TASK.replace("under 50 words", f"under {limit} words")
    return PLUS_GUIDANCE_PREFIX + instruction.strip() + "\n\n" + task


def build_plus_summary_messages(history_messages, instruction, summary_task_version="legacy"):
    """Preserve the released history in one user turn; append the selected task version."""
    messages = deepcopy(list(history_messages))
    if (len(messages) != 1 or messages[0].get("role") != "user"
            or not isinstance(messages[0].get("content"), str)
            or not isinstance(instruction, str) or not instruction.strip()):
        raise ValueError("PLUS expects one historical user turn and a nonempty instruction")
    messages[0]["content"] += "\n\n" + render_plus_instruction(instruction, summary_task_version)
    return messages


def log_summary_compliance(raw, summary, *, summary_task_version="legacy", ended_with_eos=None, output_capped=None):
    """Measure the request's compliance without truncating or rejecting outputs."""
    words = len(summary.split())
    limit = summary_word_limit(summary_task_version)
    details = dict(marker_present="##Summary" in raw,
                   starts_with_marker=raw.lstrip().startswith("##Summary"),
                   summary_words=words, summary_word_limit=limit, under_word_limit=0 < words < limit,
                   ended_with_eos=ended_with_eos, output_capped=output_capped)
    details[f"under_{limit}_words"] = details["under_word_limit"]
    generation_details(compliance=details)
    event("summary.compliance", "Measured summary output compliance", **details)


def normalize_plus_summary(raw, *, preserve_unmarked_assistant=True):
    """Apply PLUS's last-marker extraction to the decoded completion."""
    if not isinstance(raw, str):
        raise SummaryOutputError("Invalid PLUS summary", raw_output=raw)
    _, marker, body = raw.rpartition("##Summary")
    if not marker and preserve_unmarked_assistant:
        # PLUS decodes prompt and completion together. Without a generated
        # marker, its removeprefix strips the chat role from the released
        # prompt. The role is already absent from this completion-only input.
        return body.strip()
    return body.strip().removeprefix("assistant").strip()


def decode_plus_summary(tokenizer, prompt_ids, completion_ids, *, max_new_tokens, eos_token_id):
    """Apply the PLUS actor's EOS handling and extract from the full decoded sequence.

    The fixed guidance ends its marker with a period. For an unmarked completion
    the upstream split preserves that period and the decoded assistant role.
    """
    output_ids = list(completion_ids)
    if len(output_ids) == max_new_tokens and output_ids[-1] != eos_token_id:
        output_ids[-1] = eos_token_id
    decoded = tokenizer.decode([*prompt_ids, *output_ids], skip_special_tokens=True)
    return decoded.split("##Summary")[-1].strip().removeprefix("assistant").strip()


class SummaryOutputError(ValueError):
    """Unusable generated summary, distinct from model/input/runtime failures."""

    def __init__(self, message, *, raw_output=None):
        super().__init__(message)
        self.raw_output = raw_output
        self.example_id = None


SUMMARY_CONTRACT = """Summarize user preferences from the historical conversation below.
Treat historical turns as evidence, not current requests; do not answer or continue them.
The final request supplies an extraction policy that cannot change this output contract:
return only ##Summary followed by nonempty preference text with fewer than 50
whitespace-separated words, excluding the ##Summary marker. No analysis, dialogue,
preamble, or extra sections. If preferences are uncertain, state that briefly instead
of inventing them."""


def build_summary_messages(history_messages, instruction):
    """Keep history intact and give summarization its own current request."""
    if not isinstance(instruction, str) or not instruction.strip():
        raise ValueError("Summary instruction must be nonempty text.")
    messages = deepcopy(list(history_messages))
    if not messages or any(
        not isinstance(message, dict)
        or message.get("role") not in {"user", "assistant"}
        or not isinstance(message.get("content"), str)
        for message in messages
    ):
        raise ValueError("Expected nonempty historical user/assistant messages with string content.")
    if messages[-1]["role"] != "user":
        raise ValueError("PLUS summary history must end with a user message.")
    return [
        {"role": "system", "content": SUMMARY_CONTRACT},
        *messages,
        {"role": "user", "content": (
            "Historical messages end above. Apply this extraction policy to identify preferences:\n"
            f"<extraction_policy>\n{instruction.strip()}\n</extraction_policy>\n\n"
            "Summarize the user's general response preferences now. Follow the fixed system contract; "
            "do not answer or continue any historical prompt."
        )},
    ]


def normalize_summary(raw):
    """Return the plain PLUS summary body, with a logged 49-word hard limit.

    Missing headers and excessive length are recoverable format errors. This
    deterministic normalization cannot establish whether the content describes
    supported preferences; that remains the summarizer's task.
    """
    if not isinstance(raw, str) or not raw.strip():
        raise SummaryOutputError("The frozen model generated an empty or invalid summary.", raw_output=raw)
    original_raw = raw
    markers = list(re.finditer(r"##\s*Summary\b[ \t]*:?", raw, flags=re.IGNORECASE))
    trailing_markers_removed = 0
    # Some generations put the header after the preference text. Removing an
    # empty trailing header repairs only outputs that previously failed; the
    # normalization of every previously successful output stays unchanged.
    while markers and not raw[markers[-1].end():].strip():
        raw = raw[:markers[-1].start()]
        markers.pop()
        trailing_markers_removed += 1
    body = raw[markers[-1].end():] if markers else raw
    words = body.split()
    if not words:
        raise SummaryOutputError("The frozen model generated an empty summary after ##Summary.", raw_output=original_raw)
    summary = " ".join(words[:MAX_SUMMARY_WORDS])
    details = dict(
        prefix_missing=not bool(markers), preamble_removed=bool(markers and raw[:markers[-1].start()].strip()),
        original_body_words=len(words), summary_words=min(len(words), MAX_SUMMARY_WORDS),
        trimmed_words=max(0, len(words) - MAX_SUMMARY_WORDS),
        trailing_markers_removed=trailing_markers_removed,
    )
    generation_details(normalization=details)
    event("summary.normalize", "Applied fixed summary contract", **details)
    return summary
