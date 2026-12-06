import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from experiment.data import Example, Pair, audit_examples, load_examples, split_training


INSTRUCTION = "Based on this information, provide a short summary of preferences. Start your response with ##Summary"


def pin_fixture_data(root):
    upstream = root / "data/upstream"
    pins = {path.relative_to(upstream).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in upstream.glob("data/*/*.jsonl")}
    manifest = root / "reproducibility/data-sha256.json"
    manifest.parent.mkdir(exist_ok=True)
    manifest.write_text(json.dumps(pins))


def history(pair):
    return (
        "Historical preferences:\n\n"
        f"The prompt was: `{pair.prompt}`\n\n"
        f"I chose this response: `{pair.chosen}`\n\n"
        f"I rejected this response: `{pair.rejected}`"
    )


def example(index, *, prompt=None, train_prompt=None, history_pair=None):
    pair = Pair(prompt or f"question {index}", "preferred", "rejected")
    return Example(
        example_id=f"uf-p-2/train/{index}", dataset="uf-p-2", source_id=str(index),
        history=history(history_pair or Pair("historical question", "old preferred", "old rejected")),
        seed_instruction=INSTRUCTION, reward_pair=pair,
        train_pair=Pair(train_prompt or f"rm question {index}", "preferred", "rejected"),
        eval_pair=pair, label=4,
    )


class DataTests(unittest.TestCase):
    def test_reconstructs_upstream_prompt_and_uniquely_identifies_rows(self):
        original = example(0)
        row = {
            "id": "same-user", "dataset": "uf-p2", "label": 4,
            "context_messages": original.summary_messages(INSTRUCTION),
            "reward_prompt": "target", "chosen": "yes", "rejected": "no",
            "train_prompt": "training target", "train_chosen": "yes", "train_rejected": "no",
            "eval_prompt": "evaluation target", "eval_chosen": "yes", "eval_rejected": "no",
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "train.jsonl"
            path.write_text(json.dumps(row) + "\n" + json.dumps(row) + "\n")
            loaded = load_examples(path, "uf-p-2")
        self.assertNotEqual(loaded[0].example_id, loaded[1].example_id)
        self.assertEqual(loaded[0].summary_messages(loaded[0].seed_instruction), row["context_messages"])
        self.assertNotIn(INSTRUCTION, loaded[0].history_messages[0]["content"])
        self.assertEqual(loaded[0].train_pair.prompt, "training target")
        messages = loaded[0].history_messages
        messages[0]["content"] = "mutated"
        self.assertEqual(loaded[0].history, original.history)

    def test_preference_order_does_not_hide_overlap(self):
        self.assertEqual(Pair("User: q", "a", "b").key, Pair("q", "b", "a").key)
        self.assertEqual(Pair("\n user:\tq ", "a", "b").key, Pair("q", "b", "a").key)

    def test_empty_response_is_a_valid_output(self):
        original = example(0)
        row = {
            "id": 0, "context_messages": original.summary_messages(INSTRUCTION),
            "reward_prompt": "question", "chosen": "answer", "rejected": "",
            "train_prompt": "other question", "train_chosen": "answer", "train_rejected": "",
            "eval_prompt": "third question", "eval_chosen": "answer", "eval_rejected": "",
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "train.jsonl"
            path.write_text(json.dumps(row) + "\n")
            loaded = load_examples(path, "uf-p-2")
        self.assertEqual(loaded[0].reward_pair.rejected, "")
        self.assertFalse(loaded[0].reward_pair.identical_responses)

    def test_split_groups_same_feedback_prompt_and_is_reproducible(self):
        examples = [example(i, prompt=f"question {i // 2}") for i in range(20)]
        first = split_training(examples, validation_fraction=0.2, seed=8)
        second = split_training(examples, validation_fraction=0.2, seed=8)
        self.assertEqual(first, second)
        self.assertFalse({x.reward_pair.prompt for x in first.train} & {x.reward_pair.prompt for x in first.validation})
        self.assertEqual(len(first.train) + len(first.validation), len(examples))

    def test_excludes_invalid_or_leaking_training_rows_with_reasons(self):
        examples = [example(i) for i in range(10)]
        bad = example(100, history_pair=Pair("question 100", "preferred", "rejected"))
        result = split_training(examples + [bad], validation_fraction=0.2)
        self.assertIn(bad.example_id, result.excluded_train_ids)
        self.assertIn("own_target_in_history", result.info["exclusions"][bad.example_id])

    def test_purges_rm_and_history_exposure_to_validation_targets(self):
        base = [example(i) for i in range(20)]
        validation = split_training(base, validation_fraction=0.1, seed=42).validation
        heldout_pair = validation[0].reward_pair
        retained = [x for x in base if x not in validation][:2]
        exposed_rm = example(int(retained[0].source_id), train_prompt=heldout_pair.prompt)
        exposed_history = example(int(retained[1].source_id), history_pair=heldout_pair)
        replacements = {retained[0].example_id: exposed_rm, retained[1].example_id: exposed_history}
        examples = [replacements.get(x.example_id, x) for x in base]
        result = split_training(examples, validation_fraction=0.1, seed=42)
        self.assertIn(exposed_rm.example_id, result.excluded_train_ids)
        self.assertIn(exposed_history.example_id, result.excluded_train_ids)
        self.assertIn("rm_target_matches_validation_prompt", result.info["exclusions"][exposed_rm.example_id])
        self.assertIn("history_contains_validation_target", result.info["exclusions"][exposed_history.example_id])

    def test_audit_flags_official_overlap_without_modifying_examples(self):
        training = [example(1), example(2)]
        test = [example(3, prompt="question 1")]
        report = audit_examples(training, test)
        self.assertEqual(report["overlap"]["train_reward_to_test_reward_pairs"], 1)
        self.assertTrue(report["blockers"])
        self.assertEqual(test[0].reward_pair.prompt, "question 1")

    def test_paper_audit_uses_eval_targets_for_overlap(self):
        from dataclasses import replace

        train = example(1)
        test = replace(example(2), eval_pair=train.train_pair)
        report = audit_examples([train], [test], evaluation_pair="eval")
        self.assertEqual(report["overlap"]["train_rm_to_test_eval_pairs"], 1)
        self.assertEqual(report["overlap"]["train_reward_to_test_eval_pairs"], 0)
        self.assertTrue(report["blockers"])
        self.assertFalse(audit_examples([train], [test])["blockers"])


if __name__ == "__main__":
    unittest.main()
