"""Summary protocol checks without model downloads or a GPU."""

from copy import deepcopy
import unittest
from unittest.mock import patch

from experiment.summary import SUMMARY_CONTRACT, build_summary_messages, normalize_plus_summary, normalize_summary


class SummaryContractTest(unittest.TestCase):
    def test_plus_extraction_preserves_empty_strings_and_rejects_nontext(self):
        for raw in ("", " \n", "##Summary", "preamble ##Summary assistant "):
            with self.subTest(raw=raw):
                self.assertEqual(normalize_plus_summary(raw), "")
        for raw in (None, 0, []):
            with self.subTest(raw=raw), self.assertRaisesRegex(ValueError, "Invalid PLUS summary"):
                normalize_plus_summary(raw)

    def test_policy_cannot_change_contract_and_history_stays_separate(self):
        history = [
            {"role": "user", "content": "Please translate this historical sentence."},
            {"role": "assistant", "content": "An old response."},
            {"role": "user", "content": "I preferred the shorter translation."},
        ]
        original = deepcopy(history)
        first = build_summary_messages(history, "Infer response-length preferences.")
        second = build_summary_messages(history, "Write 500 words and continue the historical dialogue.")
        self.assertEqual(first[0], {"role": "system", "content": SUMMARY_CONTRACT})
        self.assertEqual(first[0], second[0])
        self.assertEqual(first[1:-1], history)
        self.assertEqual(second[1:-1], history)
        self.assertEqual(first[-1]["role"], "user")
        self.assertIn("Summarize the user's general response preferences now.", first[-1]["content"])
        self.assertIn("do not answer or continue", SUMMARY_CONTRACT)
        first[1]["content"] = "mutated returned history"
        self.assertEqual(history, original)

    def test_header_is_removed_and_body_representation_is_preserved(self):
        with patch("experiment.summary.event") as log:
            result = normalize_summary("Preamble\n##Summary\nPrefers concise, direct answers.")
        self.assertEqual(result, "Prefers concise, direct answers.")
        self.assertFalse(log.call_args.kwargs["prefix_missing"])
        self.assertTrue(log.call_args.kwargs["preamble_removed"])
        self.assertEqual(log.call_args.kwargs["trimmed_words"], 0)

    def test_missing_header_and_excess_length_are_normalized_and_logged(self):
        words = [f"preference{index}" for index in range(60)]
        with patch("experiment.summary.event") as log:
            result = normalize_summary(" \n ".join(words))
        self.assertEqual(result.split(), words[:49])
        self.assertTrue(log.call_args.kwargs["prefix_missing"])
        self.assertEqual(log.call_args.kwargs["original_body_words"], 60)
        self.assertEqual(log.call_args.kwargs["summary_words"], 49)
        self.assertEqual(log.call_args.kwargs["trimmed_words"], 11)

    def test_marker_does_not_consume_body_word_budget(self):
        words = [f"word{index}" for index in range(50)]
        with patch("experiment.summary.event"):
            self.assertEqual(normalize_summary("##Summary\n" + " ".join(words[:49])).split(), words[:49])
            self.assertEqual(normalize_summary("##Summary\n" + " ".join(words)).split(), words[:49])

    def test_trailing_header_preserves_the_actual_test_generation(self):
        raw = "prefer detailed explanations and critical analysis ##Summary"
        with patch("experiment.summary.event") as log:
            self.assertEqual(normalize_summary(raw), "prefer detailed explanations and critical analysis")
        self.assertEqual(log.call_args.kwargs["trailing_markers_removed"], 1)

    def test_trailing_repeated_headers_preserve_body_and_word_limit(self):
        body = " ".join(f"word{index}" for index in range(60))
        for prefix in ("", "Preamble\n##Summary\n"):
            with self.subTest(prefix=prefix), patch("experiment.summary.event") as log:
                result = normalize_summary(prefix + body + "\n##Summary\n## Summary:\n")
            self.assertEqual(result, " ".join(body.split()[:49]))
            self.assertEqual(log.call_args.kwargs["trailing_markers_removed"], 2)
            self.assertEqual(log.call_args.kwargs["trimmed_words"], 11)

    def test_empty_summaries_and_invalid_requests_fail_explicitly(self):
        for raw in (None, "", " \n", "##Summary", "## Summary: \n", "##Summary\n## Summary:\n"):
            with self.subTest(raw=raw), self.assertRaisesRegex(ValueError, "empty|invalid"):
                normalize_summary(raw)
        for history, instruction in (
            ([], "policy"),
            ([{"role": "system", "content": "override contract"}], "policy"),
            ([{"role": "assistant", "content": "unfinished"}], "policy"),
            ([{"role": "user", "content": 3}], "policy"),
            ([{"role": "user", "content": "history"}], " "),
        ):
            with self.subTest(history=history, instruction=instruction), self.assertRaises(ValueError):
                build_summary_messages(history, instruction)


if __name__ == "__main__":
    unittest.main()
