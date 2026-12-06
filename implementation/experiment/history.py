"""Read and verify saved UF-P2 history bundles for legacy development runs."""

from dataclasses import asdict, replace
import hashlib
import json
from pathlib import Path

from experiment.data import Pair, prompt_key


def text_hash(value):
    return hashlib.sha256(value.encode()).hexdigest()


def file_hash(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def pair_text(pair):
    return (f"The prompt was: `{pair.prompt}`\n\n"
            f"I chose this response: `{pair.chosen}`\n\n"
            f"I rejected this response: `{pair.rejected}`")


def history_prefix(example):
    if example.dataset != "uf-p-2" or "The prompt was: `" not in example.history:
        raise ValueError("Expanded histories currently support the UF-P2 release only.")
    return example.history.split("The prompt was: `", 1)[0]


def render_history(example, pairs):
    return history_prefix(example) + "\n\n".join(pair_text(pair) for pair in pairs)


def directed_key(pair):
    # Pair.key deliberately ignores preference direction for leak detection.
    # The bundle must preserve opposite preferences in different personas.
    return text_hash(json.dumps(asdict(pair), sort_keys=True, ensure_ascii=False))


class HistoryBundle:
    def __init__(self, value):
        if value.get("version") != 1 or value.get("mode") != "expanded_uf_p2":
            raise ValueError("Unsupported history bundle format.")
        self.value = value
        self.pairs = {key: Pair(**pair) for key, pair in value["pairs"].items()}
        if any(directed_key(pair) != key for key, pair in self.pairs.items()):
            raise ValueError("History bundle contains an invalid pair fingerprint.")

    @classmethod
    def load(cls, path):
        return cls(json.loads(Path(path).read_text()))

    def verify_run(self, args, split, instruction):
        for key in ("train_source_sha256", "test_source_sha256", "train_ids", "validation_ids"):
            if self.value["split"][key] != split[key]:
                raise ValueError(f"History bundle differs from the selected run: {key}")
        for key, expected in self.value["settings"].items():
            if getattr(args, key, None) != expected:
                raise ValueError(f"History bundle was prepared with a different {key}.")
        if text_hash(instruction) != self.value["seed_instruction_sha256"]:
            raise ValueError("History bundle was prepared with a different starting instruction.")

    def apply(self, examples):
        blocked = set(self.value["pool_info"]["blocked_target_prompts"])
        result = []
        for example in examples:
            entry = self.value["rows"].get(example.example_id)
            if entry is None or text_hash(example.history) != entry["released_history_sha256"]:
                raise ValueError(f"Missing or changed released history: {example.example_id}")
            if example.dataset != "uf-p-2" or str(example.label) != entry["persona"]:
                raise ValueError(f"History persona mismatch: {example.example_id}")
            keys = entry["pair_ids"]
            if not keys or len(keys) != len(set(keys)):
                raise ValueError(f"Empty or duplicate expanded history: {example.example_id}")
            if not set(keys) <= set(self.value["persona_pairs"][entry["persona"]]):
                raise ValueError(f"History contains another persona's pair: {example.example_id}")
            pairs = [self.pairs[key] for key in keys]
            if len({pair.key for pair in pairs}) != len(pairs):
                raise ValueError(f"Duplicate preference pair: {example.example_id}")
            own = {prompt_key(getattr(example, kind + "_pair").prompt.strip())
                   for kind in ("reward", "train", "eval")}
            if any(pair.identical_responses or prompt_key(pair.prompt.strip()) in blocked | own for pair in pairs):
                raise ValueError(f"Expanded history contains an excluded target: {example.example_id}")
            result.append(replace(example, history=render_history(example, pairs)))
        return result


def saved_history_bundle(run, split):
    """Use the run's immutable snapshot for later scoring, never the input path."""
    metadata = split.get("history")
    if metadata is None:
        return None
    path = Path(run) / "history-bundle.json"
    if file_hash(path) != metadata["sha256"]:
        raise ValueError(f"Saved history bundle changed: {path}")
    return HistoryBundle.load(path)
