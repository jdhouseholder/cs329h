"""Read PLUS releases without changing their official test rows.

The source contains separate reward, train and eval pairs. Training feedback uses
reward pairs, RM updates use train pairs, and PLUS reports eval-pair accuracy.
The run's evaluation_pair setting distinguishes corrected scoring from legacy runs.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import random
import re

_INSTRUCTION_BOUNDARY = "\n\nBased on this information, "
_UF_HISTORY = re.compile(
    r"The prompt was: `(.*?)`\n\nI chose this response: `(.*?)`\n\n"
    r"I rejected this response: `(.*?)`(?=\n\nThe prompt was: |\Z)", re.DOTALL
)
_PRISM_HISTORY = re.compile(
    r"##Past conversation \d+##\s*###Prompt###\s*(.*?)\s*"
    r"###Chosen response###\s*(.*?)\s*###Rejected response###\s*(.*?)"
    r"(?=\n\n##Past conversation|\Z)", re.DOTALL
)


def prompt_key(prompt: str) -> str:
    """Match source chat-role capitalization and insignificant whitespace."""
    prompt = re.sub(r"\b(user|assistant):\s*", lambda m: m[1].capitalize() + ": ", prompt.strip(), flags=re.I)
    return " ".join(prompt.removeprefix("User: ").split())


def verify_paper_data_hashes(root: Path, dataset: str, hashes: dict[str, str]) -> None:
    """Check both paper splits against the release used for the benchmark."""
    pins = json.loads((root / "reproducibility/data-sha256.json").read_text())
    for name in ("train.jsonl", "test.jsonl"):
        key = f"data/{dataset}/{name}"
        if hashes.get(name) != pins[key]:
            raise ValueError(f"{key} differs from the pinned PLUS release")


@dataclass(frozen=True)
class Pair:
    prompt: str
    chosen: str
    rejected: str

    @property
    def key(self) -> str:
        # Ignore order: reversing the preference label does not make new data.
        value = [prompt_key(self.prompt), sorted((" ".join(self.chosen.split()), " ".join(self.rejected.split())))]
        return hashlib.sha256(json.dumps(value, ensure_ascii=False).encode()).hexdigest()

    @property
    def identical_responses(self) -> bool:
        return " ".join(self.chosen.split()) == " ".join(self.rejected.split())


@dataclass(frozen=True)
class Example:
    example_id: str
    dataset: str
    source_id: str
    history: str
    seed_instruction: str
    reward_pair: Pair
    train_pair: Pair
    eval_pair: Pair
    user_id: str | None = None
    label: int | None = None
    source_dataset: str = ""

    @property
    def history_messages(self) -> list[dict[str, str]]:
        return [{"role": "user", "content": self.history}]

    def summary_messages(self, instructions: str) -> list[dict[str, str]]:
        return [{"role": "user", "content": self.history + "\n\n" + instructions}]

    @property
    def history_pairs(self) -> tuple[Pair, ...]:
        pattern = _PRISM_HISTORY if self.dataset == "prism" else _UF_HISTORY
        return tuple(Pair(*values) for values in pattern.findall(self.history))


def load_examples(path: str | Path, dataset: str, split: str | None = None) -> list[Example]:
    """Load a released JSONL file; IDs remain unique even when PRISM IDs repeat."""
    if dataset not in {"uf-p-2", "uf-p-4", "prism"}:
        raise ValueError(f"Unsupported dataset: {dataset}")
    path = Path(path)
    split = path.stem if split is None else split
    examples = []
    with path.open() as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            messages = row["context_messages"]
            if len(messages) != 1 or messages[0].get("role") != "user":
                raise ValueError(f"{path}:{line_number}: expected one user context message")
            content = messages[0]["content"]
            if _INSTRUCTION_BOUNDARY not in content:
                raise ValueError(f"{path}:{line_number}: cannot identify seed instruction")
            history, suffix = content.rsplit(_INSTRUCTION_BOUNDARY, 1)
            instruction = "Based on this information, " + suffix
            if not instruction.endswith("##Summary"):
                raise ValueError(f"{path}:{line_number}: unexpected summary instruction suffix")

            def pair(prefix: str) -> Pair:
                prompt_field = prefix + "prompt" if prefix else "reward_prompt"
                values = [row[prompt_field], row[prefix + "chosen"], row[prefix + "rejected"]]
                if any(not isinstance(value, str) for value in values):
                    raise ValueError(f"{path}:{line_number}: non-text preference pair")
                return Pair(*values)

            example = Example(
                example_id=f"{dataset}/{split}/{line_number}", dataset=dataset,
                source_id=str(row["id"]), history=history, seed_instruction=instruction,
                reward_pair=pair(""), train_pair=pair("train_"), eval_pair=pair("eval_"),
                user_id=row.get("user_id"), label=row.get("label"), source_dataset=row.get("dataset", ""),
            )
            if not example.history_pairs:
                raise ValueError(f"{path}:{line_number}: no parseable historical preference pairs")
            examples.append(example)
    if not examples:
        raise ValueError(f"Empty dataset: {path}")
    return examples


@dataclass(frozen=True)
class TrainingSplit:
    train: list[Example]
    validation: list[Example]
    excluded_train_ids: list[str]
    info: dict


def split_training(examples: list[Example], validation_fraction: float = 0.1, seed: int = 42) -> TrainingSplit:
    """Group feedback prompts, then purge training exposure to validation labels.

    Exclusions apply to the released training pool only and are recorded by ID.
    No official test rows are modified by this function.
    """
    if not 0 < validation_fraction < 1:
        raise ValueError("validation_fraction must be strictly between 0 and 1")
    exclusions = {}
    clean = []
    history_keys = {}
    for example in examples:
        keys = {pair.key for pair in example.history_pairs}
        history_keys[example.example_id] = keys
        reasons = []
        if example.reward_pair.identical_responses or example.train_pair.identical_responses:
            reasons.append("identical_chosen_rejected")
        if example.reward_pair.key in keys or example.train_pair.key in keys:
            reasons.append("own_target_in_history")
        if reasons:
            exclusions[example.example_id] = reasons
        else:
            clean.append(example)
    groups = sorted({prompt_key(example.reward_pair.prompt) for example in clean})
    if len(groups) < 2:
        raise ValueError("Need at least two distinct feedback prompts to create validation data")
    random.Random(seed).shuffle(groups)
    validation_groups = set(groups[:min(len(groups) - 1, max(1, math.ceil(len(groups) * validation_fraction)))])
    validation = [example for example in clean if prompt_key(example.reward_pair.prompt) in validation_groups]
    validation_keys = {example.reward_pair.key for example in validation}
    train = []
    for example in clean:
        if prompt_key(example.reward_pair.prompt) in validation_groups:
            continue
        reasons = []
        if prompt_key(example.train_pair.prompt) in validation_groups:
            reasons.append("rm_target_matches_validation_prompt")
        if history_keys[example.example_id] & validation_keys:
            reasons.append("history_contains_validation_target")
        if reasons:
            exclusions[example.example_id] = reasons
        else:
            train.append(example)
    if not train or not validation:
        raise ValueError("Data exclusions leave an empty training or validation split")
    counts = Counter(reason for reasons in exclusions.values() for reason in reasons)
    info = {
        "seed": seed, "validation_fraction": validation_fraction,
        "grouping": "normalized feedback prompt", "input_rows": len(examples),
        "train_rows": len(train), "validation_rows": len(validation),
        "exclusion_counts": dict(counts), "exclusions": exclusions,
        "validation_histories_containing_other_validation_targets": sum(
            bool(history_keys[example.example_id] & validation_keys) for example in validation
        ),
    }
    return TrainingSplit(train, validation, list(exclusions), info)


def audit_examples(train: list[Example], test: list[Example], *, evaluation_pair: str = "reward") -> dict:
    """Measure overlap against the target fields used by this evaluation."""
    if not train or not test:
        raise ValueError("Audit requires nonempty released training and test data")
    if evaluation_pair not in {"reward", "eval"}:
        raise ValueError(f"Unknown evaluation pair: {evaluation_pair}")
    report = {"evaluation_pair": evaluation_pair, "blockers": [], "warnings": [], "train": {}, "test": {}}
    pair_sets = {}
    history_sets = {}
    prompt_sets = {}
    for name, examples in (("train", train), ("test", test)):
        pairs = {kind: {getattr(example, kind + "_pair").key for example in examples} for kind in ("reward", "train", "eval")}
        prompts = {kind: {prompt_key(getattr(example, kind + "_pair").prompt) for example in examples} for kind in pairs}
        own_history = Counter()
        histories = set()
        for example in examples:
            keys = {pair.key for pair in example.history_pairs}
            histories.update(keys)
            for kind in pairs:
                own_history[kind] += getattr(example, kind + "_pair").key in keys
        stats = {
            "rows": len(examples), "unique_source_ids": len({example.source_id for example in examples}),
            "label_counts": dict(Counter(str(example.label) for example in examples)),
            "source_dataset_counts": dict(Counter(example.source_dataset for example in examples)),
            "unique_pairs": {kind: len(values) for kind, values in pairs.items()},
            "own_target_in_history": dict(own_history),
            "identical_responses": {
                kind: sum(getattr(example, kind + "_pair").identical_responses for example in examples) for kind in pairs
            },
            "empty_responses": {
                kind: {
                    side: sum(not getattr(getattr(example, kind + "_pair"), side).strip() for example in examples)
                    for side in ("chosen", "rejected")
                }
                for kind in pairs
            },
        }
        report[name] = stats
        pair_sets[name], history_sets[name], prompt_sets[name] = pairs, histories, prompts
    test_targets = pair_sets["test"][evaluation_pair]
    overlaps = {}
    for name, observed in (("reward", pair_sets["train"]["reward"]), ("rm", pair_sets["train"]["train"]),
                           ("history", history_sets["train"])):
        key = f"train_{name}_to_test_{evaluation_pair}_pairs"
        overlaps[key] = len(observed & test_targets)
        if overlaps[key]:
            report["blockers"].append(f"Released split overlap: {key}={overlaps[key]}")
    overlaps[f"train_reward_to_test_{evaluation_pair}_prompts"] = len(
        prompt_sets["train"]["reward"] & prompt_sets["test"][evaluation_pair]
    )
    overlaps["test_history_to_train_reward_pairs"] = len(history_sets["test"] & pair_sets["train"]["reward"])
    report["overlap"] = overlaps
    if report["test"]["own_target_in_history"][evaluation_pair]:
        report["blockers"].append(f"Official test includes {evaluation_pair} targets in their own summary histories")
    if report["test"]["identical_responses"][evaluation_pair]:
        report["blockers"].append(f"Official test contains identical chosen/rejected {evaluation_pair} responses")
    if report["train"]["own_target_in_history"]["reward"] or report["train"]["own_target_in_history"]["train"]:
        report["warnings"].append("Training rows containing their own targets are excluded during split preparation")
    if any(report["train"]["identical_responses"][kind] for kind in ("reward", "train")):
        report["warnings"].append("Training rows with identical chosen/rejected targets are excluded during split preparation")
    if any(count for split in ("train", "test") for kind in ("reward", "train") for count in report[split]["empty_responses"][kind].values()):
        report["warnings"].append("Empty responses are preserved as valid outputs; tokenization must include assistant/EOS tokens")
    train_labels = {example.label for example in train if example.label is not None}
    test_labels = {example.label for example in test if example.label is not None}
    if train_labels != test_labels:
        report["blockers"].append(f"Released training/test persona labels disagree: {sorted(train_labels)} vs {sorted(test_labels)}")
    if train[0].dataset == "uf-p-4" and "uf-p2" in report["train"]["source_dataset_counts"]:
        report["warnings"].append("UF-P4 rows carry source dataset tag 'uf-p2'; directory name is used instead")
    if overlaps["test_history_to_train_reward_pairs"]:
        report["warnings"].append("Official test histories include some training reward pairs; histories are preserved as released")
    report["warnings"].append("Repeated train_* targets are preserved; report RM update counts rather than claiming unique training pairs")
    return report
