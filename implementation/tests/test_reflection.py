import json
from pathlib import Path
import runpy
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from experiment.reflection import final_policy_block, resolve_reflection_settings


class ReflectionParsingTests(unittest.TestCase):
    def test_reflection_minibatch_restores_saved_setting_and_preserves_override(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "gepa-42"
            (output.parent / "plan.json").write_text(json.dumps({"runs": [{"config": {
                "output": str(output), "reflection_minibatch_size": 2,
                "reflection_tokens": 2048,
            }}]}))
            for explicit, expected in ((None, 2), (1, 1)):
                args = SimpleNamespace(reflection_tokens=2048,
                                       reflection_minibatch_size=explicit)
                resolve_reflection_settings(args, output)
                self.assertEqual(args.reflection_minibatch_size, expected)

    def test_reflection_minibatch_rejects_invalid_values(self):
        with tempfile.TemporaryDirectory() as directory:
            for size in (0, -1, True, 1.5):
                with self.subTest(size=size):
                    args = SimpleNamespace(reflection_minibatch_size=size)
                    with self.assertRaisesRegex(ValueError, "minibatch size must be a positive integer"):
                        resolve_reflection_settings(args, Path(directory) / "run")

    def test_explicit_policy_separates_reasoning_and_preserves_content(self):
        policy = "Compare responses.\nUse examples to infer preferences."
        for label in ("Final policy:", "### Final policy", "**Final policy:**", "__Final policy:__"):
            with self.subTest(label=label):
                for body in (policy, "```text\n" + policy + "\n```", "~~~\n" + policy + "\n~~~"):
                    self.assertEqual(final_policy_block("Analysis of the feedback.\n" + label + "\n" + body),
                                     "```\n" + policy + "\n```")

    def test_only_empty_incomplete_or_undelimited_outputs_are_rejected(self):
        for raw in ("Analysis without a final proposal.", "Final policy:\n", "Final policy:\n```\nunfinished",
                    "Final policy:\n~~~\nunfinished", "Final policy:\n```\n\n```",
                    "```\nDraft one.\n```\n```\nDraft two.\n```", "```\nFinal policy:\n```"):
            with self.subTest(raw=raw):
                self.assertIsNone(final_policy_block(raw))

    def test_final_block_survives_earlier_drafts_and_trailing_commentary(self):
        raw = "Reasoning:\n```\nEarlier draft.\n```\nFinal policy:\n```\nFinal instructions.\n```\nExplanation."
        self.assertEqual(final_policy_block(raw), "```\nFinal instructions.\n```")
        self.assertEqual(final_policy_block("Final policy:\nDraft.\nFinal policy:\nFinal instructions."),
                         "```\nFinal instructions.\n```")

    def test_personas_domain_examples_and_instruction_formats_are_scored_not_filtered(self):
        for policy in (
            "The user prefers brevity. Check whether their choices support this hypothesis.",
            "##Summary\nInfer the user's preference from each contrast.",
            "<fixed_summarizer_task>Summarize the evidence.</fixed_summarizer_task>",
            "### Reasoning\nCompare the alternatives before writing the summary.",
            "\n".join(f"Step {i}: Examine response traits." for i in range(10)),
        ):
            with self.subTest(policy=policy):
                self.assertEqual(final_policy_block("Final policy:\n```\n" + policy + "\n```"),
                                 "```\n" + policy + "\n```")

    def test_redundant_labels_and_unlabeled_single_block(self):
        policy = "Compare chosen and rejected responses."
        for raw in ("```text\nFinal policy:\n" + policy + "\n```",
                    "Reasoning.\n### Final policy\nFinal policy:\n" + policy,
                    "Reasoning.\n```\n" + policy + "\n```"):
            self.assertEqual(final_policy_block(raw), "```\n" + policy + "\n```")
        self.assertIsNone(final_policy_block("Reasoning.\nFinal policy selection should preserve evidence."))

    def test_nested_example_blocks_round_trip_through_gepa_parser(self):
        from gepa.strategies.instruction_proposal import InstructionProposalSignature
        policy = "An example format:\n```text\n##Summary Brief answers.\n```\nUse the user's evidence."
        raw = "Final policy:\n````\n" + policy + "\n````"
        parsed = final_policy_block(raw)
        self.assertIsNotNone(parsed)
        self.assertEqual(InstructionProposalSignature.output_extractor(parsed)["new_instruction"], policy)

    def test_token_capped_output_needs_a_complete_final_block(self):
        self.assertIsNone(final_policy_block("Final policy:\nAn unfinished instruction", require_fence=True))
        self.assertEqual(final_policy_block("Final policy:\n```\nComplete instruction.\n```\nUnfinished analysis",
                                            require_fence=True), "```\nComplete instruction.\n```")

    def test_final_fence_excludes_title_preamble_and_trailing_commentary(self):
        policy = 'Compare choices.\nPreserve ambiguity.'
        for prefix in ('### Final policy: My policy\n',
                       'Final policy:\nHere is the revised policy:\n'):
            raw = 'Analysis.\n' + prefix + '```text\n' + policy + '\n```\nThis addresses failure 2.'
            for require_fence in (False, True):
                with self.subTest(prefix=prefix, require_fence=require_fence):
                    self.assertEqual(final_policy_block(raw, require_fence=require_fence),
                                     '```\n' + policy + '\n```')

    def test_paper_rejects_embedded_examples_and_competing_policy_sections(self):
        cases = (
            'Final policy:\n1. Compare the responses.\nExample:\n```\nExample output.\n```',
            'Analysis.\n```\nProposed instructions.\n```\n\nFinal policy: This addresses the feedback.',
            '### Final Policy Instructions\n1. Compare pairs.\nFinal policy: The above fixes the problem.',
            'Analysis with an example:\n```\nExample.\n```',
            'Final policy:\n````\nPartial policy with an example.\n```',
        )
        for raw in cases:
            for capped in (False, True):
                with self.subTest(raw=raw, capped=capped):
                    self.assertIsNone(final_policy_block(raw, require_fence=capped, explicit_boundaries=True))

    def test_paper_preserves_complete_policies_with_nested_examples_or_unfenced_prose(self):
        from gepa.strategies.instruction_proposal import InstructionProposalSignature

        policy = 'Compare individual choices.\n```\nAn example.\n```\nPreserve uncertainty.'
        raw = 'Scratch work.\nFinal policy:\n````\n' + policy + '\n````\nComment on the change.'
        for capped in (False, True):
            block = final_policy_block(raw, require_fence=capped, explicit_boundaries=True)
            self.assertEqual(InstructionProposalSignature.output_extractor(block)['new_instruction'], policy)
        prose = 'Review the response pairs.\nSummarize what the user prefers.'
        for raw in (f'Final policy:\n{prose}', f'Final policy:\nFinal policy:\n{prose}', f'```\n{prose}\n```'):
            self.assertEqual(final_policy_block(raw, explicit_boundaries=True), f'```\n{prose}\n```')

    def test_replay_uses_saved_seed_feedback_parent_and_prism_word_limit(self):
        from experiment.summary import PRISM_SEED_GUIDANCE

        class LM:
            def summarize(self, history, policy):
                return policy

            def __call__(self, prompt):
                self.prompt = prompt
                return "````\nPolicy with example:\n```\nExample.\n```\n````"

        script = Path(__file__).resolve().parents[1] / "scripts/check-reflection-replay.py"
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory)
            output = source / "diagnostic"
            (source / "seed-instruction.txt").write_text(PRISM_SEED_GUIDANCE + "\n")
            (source / "reflection-template.txt").write_text("Current: <curr_param>\nFeedback: <side_info>")
            (source / "config.json").write_text(json.dumps({"protocol": "plus-paper", "dataset": "prism",
                                                            "summary_task_version": "fixed-prism-v1"}))
            record = {"kind": "reflection", "round": 4, "input_messages": [
                {"role": "user", "content": "Current: Evaluate this parent.\nFeedback: A saved trajectory."}]}
            (source / "generations.jsonl").write_text(json.dumps(record) + "\n")
            lm = LM()
            rows = [SimpleNamespace(example_id="train-1", history_messages=[{"role": "user", "content": "history"}])]
            with patch("experiment.models.load_frozen_lm", return_value=lm), \
                    patch("experiment.data.load_examples", return_value=rows), \
                    patch.dict("os.environ", {}), patch.object(sys, "path", list(sys.path)), \
                    patch.object(sys, "argv", [str(script), str(source), str(output), "--samples", "1", "--histories", "1"]):
                runpy.run_path(str(script), run_name="__main__")
            report = json.loads((output / "report.json").read_text())
            self.assertEqual(report["seed"]["summaries"], [PRISM_SEED_GUIDANCE])
            self.assertIn("100 words", lm.prompt)
            self.assertIn("Evaluate this parent.", lm.prompt)
            self.assertIn("A saved trajectory.", lm.prompt)
            self.assertEqual(report["proposals"][0]["policy"], "Policy with example:\n```\nExample.\n```")

    def test_ambiguous_final_blocks_never_truncate_or_replace_the_policy(self):
        cases = (
            'Final policy:\n```\nCompare pairs.\n```\nFinal policy: The block above fixes omissions.',
            'Final policy:\n```\nCompare pairs.\n```\nFinal policy:\n```\nDifferent proposal.\n```',
            'Final policy:\n```\nCompare pairs.\nExample:\n```\n##Summary Brief.\n```\nPreserve ambiguity.\n```',
            'Final policy:\n```\nCompare pairs.\nExample:\n```text\n##Summary Brief.\n```\nPreserve ambiguity.\n```',
            'Final policy:\n```\nFirst proposal.\n```\n```\nSecond proposal.\n```',
        )
        for raw in cases:
            for require_fence in (False, True):
                with self.subTest(raw=raw, require_fence=require_fence):
                    self.assertIsNone(final_policy_block(raw, require_fence=require_fence))


if __name__ == "__main__":
    unittest.main()
