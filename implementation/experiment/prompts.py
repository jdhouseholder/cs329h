"""Load an optional initial shared extraction instruction."""

from pathlib import Path


def read_prompt0(path):
    path = Path(path).expanduser()
    try:
        text = path.read_text(encoding="utf-8").strip()
    except (OSError, UnicodeError) as error:
        raise ValueError(f"Cannot read prompt0 as UTF-8 text: {path}: {error}") from error
    if not text:
        raise ValueError(f"prompt0 must contain a nonempty instruction: {path}")
    return text


def read_reflection_prompt(path, kind):
    """Load a saved reflection prompt before models or output directories exist."""
    path = Path(path).expanduser()
    try:
        text = path.read_text(encoding="utf-8").strip()
    except (OSError, UnicodeError) as error:
        raise ValueError(f"Cannot read reflection {kind}: {path}: {error}") from error
    if not text:
        raise ValueError(f"Reflection {kind} must be nonempty: {path}")
    if kind == "template":
        from gepa.strategies.instruction_proposal import InstructionProposalSignature

        InstructionProposalSignature.validate_prompt_template(text)
    return text
