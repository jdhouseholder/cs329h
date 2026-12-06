import argparse
import hashlib
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from experiment.adapter import _summary_identity, fixed_reflection_template
from experiment.models import FrozenLM, REFLECTION_SYSTEM
from experiment.protocol import resolve_protocol, rollout_batches
from experiment.summary import (
    PLUS_SEED_GUIDANCE, PRISM_SEED_GUIDANCE, log_summary_compliance, normalize_plus_summary,
    render_plus_instruction, seed_guidance,
)
from gepa.strategies.instruction_proposal import InstructionProposalSignature

# Prompt file hashes from final-seed-42-reviewed/runs/prism/attempt-001.
PRISM_RUN_FILES = {
    "seed-instruction.txt": "27c5607b2f239cf1f7e8fb6a3c31c4d1d025a0f7252eb8a1e869055b7e6e9ae0",
    "summary-contract.txt": "ddd7f6faa2543566da4974436a28118d34da105123a857943bfa7d5f11806df0",
    "reflection-template.txt": "ed08acef326e6d86fe321a04aaf4d28fccf1f2761c5fcef27d2d5207c1c95987",
    "reflection-system.txt": "e25c21dae4dfaf63102be6f900cb9c34468e95d36b4674948fcdb3830933eba4",
}


def saved_file_sha256(text):
    return hashlib.sha256((text + "\n").encode()).hexdigest()


class PrismProtocolTests(unittest.TestCase):
    def test_full_prism_uses_78_rollouts_and_100_word_contract(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "data/upstream/data/prism/train.jsonl"
            source.parent.mkdir(parents=True)
            source.write_text("{}\n" * 20000)
            args = argparse.Namespace(protocol="plus-paper", dataset="prism", seed=42,
                                      search_objective="log_probability")
            resolve_protocol(args, directory)
            self.assertEqual((args.rounds, args.summary_task_version), (78, "fixed-prism-v1"))
            self.assertEqual((args.train_limit, args.validation_limit, args.epochs), (0, 0, 1))
            self.assertEqual(args.search_objective, "log_probability")
            self.assertEqual(args.max_metric_calls, 2090)
            rows = [argparse.Namespace(example_id=str(i)) for i in range(20000)]
            batches, dropped = rollout_batches(rows, args)
            self.assertEqual((len(batches), sum(map(len, batches)), len(dropped)), (78, 19968, 32))
            args.summary_task_version = "fixed-v1"
            resolve_protocol(args, directory)
            self.assertEqual(args.summary_task_version, "fixed-v1")  # saved explicit versions replay
            args.dataset, args.summary_task_version = "uf-p-2", "fixed-prism-v1"
            with self.assertRaisesRegex(ValueError, "requires the prism dataset"):
                resolve_protocol(args, directory)

    def test_other_datasets_keep_their_default_task(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "data/upstream/data/uf-p-2/train.jsonl"
            source.parent.mkdir(parents=True)
            source.write_text("{}\n" * 512)
            args = argparse.Namespace(protocol="plus-paper", dataset="uf-p-2", seed=42)
            resolve_protocol(args, directory)
            self.assertEqual(args.summary_task_version, "fixed-v1")

    def test_seed_guidance_follows_the_task(self):
        self.assertEqual(seed_guidance("fixed-prism-v1"), PRISM_SEED_GUIDANCE)
        for version in ("fixed-v1", "fixed-100-v1"):
            self.assertEqual(seed_guidance(version), PLUS_SEED_GUIDANCE)
        with self.assertRaises(ValueError):
            seed_guidance("legacy")

    def test_prompt_texts_match_the_prism_run(self):
        expected = PRISM_RUN_FILES
        self.assertEqual(saved_file_sha256(seed_guidance("fixed-prism-v1")), expected["seed-instruction.txt"])
        contract = render_plus_instruction("[Editable extraction guidance]", "fixed-prism-v1")
        self.assertEqual(saved_file_sha256(contract), expected["summary-contract.txt"])
        template = fixed_reflection_template("fixed-prism-v1")
        self.assertEqual(saved_file_sha256(template), expected["reflection-template.txt"])
        self.assertEqual(saved_file_sha256(REFLECTION_SYSTEM), expected["reflection-system.txt"])

    def test_prompt_reflection_and_cache_use_dataset_contract(self):
        history = [{"role": "user", "content": "Historical choices"}]
        lm = FrozenLM.__new__(FrozenLM)
        lm.summary_protocol, lm.summary_task_version = "plus", "fixed-prism-v1"
        prompt = lm._summary_messages(history, "Compare choices")[0]["content"]
        self.assertIn("under 100 words", prompt)
        self.assertNotIn("under 50 words", prompt)
        self.assertNotEqual(_summary_identity(history, "policy", "fixed-v1")["summary_key"],
                            _summary_identity(history, "policy", "fixed-prism-v1")["summary_key"])
        template = fixed_reflection_template("fixed-prism-v1")
        InstructionProposalSignature.validate_prompt_template(template)
        self.assertIn("100 words", template)
        self.assertNotIn("50 words", template)

    def test_compliance_is_measured_at_100_without_trimming(self):
        for count in (75, 99, 100, 120):
            summary = " ".join(["word"] * count)
            raw = "##Summary " + summary
            self.assertEqual(normalize_plus_summary(raw), summary)
            with patch("experiment.summary.event") as event:
                log_summary_compliance(raw, summary, summary_task_version="fixed-prism-v1")
            self.assertEqual(event.call_args.kwargs["under_100_words"], count < 100)
            self.assertEqual(event.call_args.kwargs["summary_word_limit"], 100)


if __name__ == "__main__":
    unittest.main()
