import json
from pathlib import Path
import tempfile
import unittest

from experiment.cot_smoke import SmokeCheckError, check_smoke


class CotSmokeTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.output = Path(self.directory.name)

    def write(self, valid=11, invalid=1):
        (self.output / "status.json").write_text(json.dumps({"state": "complete"}))
        (self.output / "config.json").write_text(json.dumps({"method": "gepa", "rounds": 1}))
        (self.output / "metrics.json").write_text(json.dumps({"rounds": [{"search": {
            "valid_proposals": valid, "invalid_proposals": invalid}}]}))
        event = {"generation_kind": "reflection", "generated_tokens": 400,
                 "ended_with_eos": True, "output_capped": False}
        (self.output / "events.jsonl").write_text((json.dumps(event) + "\n") * (valid + invalid))

    def test_rejects_observed_three_valid_nine_invalid_smoke(self):
        self.write(3, 9)
        with self.assertRaisesRegex(SmokeCheckError, "3 valid / 9 invalid.*75.0% invalid"):
            check_smoke(self.output)

    def test_accepts_eleven_of_twelve_and_all_valid(self):
        for valid, invalid in ((11, 1), (3, 0), (9, 1)):
            with self.subTest(valid=valid, invalid=invalid):
                self.write(valid, invalid)
                self.assertIn(f"{valid} valid / {invalid} invalid", check_smoke(self.output))

    def test_missing_incomplete_or_absent_reflections_fail(self):
        for failure in ("missing", "incomplete", "rounds", "reflections", "valid"):
            with self.subTest(failure=failure):
                self.write()
                if failure == "missing":
                    (self.output / "metrics.json").unlink()
                elif failure == "incomplete":
                    (self.output / "status.json").write_text('{"state":"running"}')
                elif failure == "rounds":
                    (self.output / "metrics.json").write_text('{"rounds":[]}')
                elif failure == "reflections":
                    (self.output / "events.jsonl").write_text("")
                else:
                    self.write(0, 12)
                with self.assertRaises(SmokeCheckError):
                    check_smoke(self.output)

    def test_capped_non_eos_and_empty_reflections_fail(self):
        for change in ({"output_capped": True}, {"ended_with_eos": False}, {"generated_tokens": 0}):
            with self.subTest(change=change):
                self.write(1, 0)
                path = self.output / "events.jsonl"
                event = json.loads(path.read_text())
                event.update(change)
                path.write_text(json.dumps(event) + "\n")
                with self.assertRaisesRegex(SmokeCheckError, "empty, capped, or non-EOS"):
                    check_smoke(self.output)

    def test_summary_rejection_blocks_launch_even_when_reflections_parse(self):
        self.write(4, 0)
        with (self.output / "events.jsonl").open("a") as handle:
            handle.write(json.dumps({"stage": "gepa.summary_rejection"}) + "\n")
        with self.assertRaisesRegex(SmokeCheckError, "unusable summary"):
            check_smoke(self.output)

    def test_two_example_smoke_checks_actual_distinct_feedback_rows(self):
        self.write(1, 0)
        config_path = self.output / "config.json"
        config = json.loads(config_path.read_text())
        config["reflection_minibatch_size"] = 2
        config_path.write_text(json.dumps(config))
        events_path = self.output / "events.jsonl"
        generation = events_path.read_text()
        for feedback in (None, {"examples": 1, "example_ids": ["a"]},
                         {"examples": 2, "example_ids": ["a", "a"]}):
            with self.subTest(feedback=feedback):
                events_path.write_text(generation + (json.dumps({"stage": "reflection.feedback", **feedback}) + "\n" if feedback else ""))
                with self.assertRaisesRegex(SmokeCheckError, "distinct training rows"):
                    check_smoke(self.output, reflection_minibatch_size=2)
        events_path.write_text(generation + json.dumps({"stage": "reflection.feedback", "examples": 2,
                                                        "example_ids": ["a", "b"]}) + "\n")
        self.assertIn("1 valid / 0 invalid", check_smoke(self.output, reflection_minibatch_size=2))
        with self.assertRaisesRegex(SmokeCheckError, "differs"):
            check_smoke(self.output, reflection_minibatch_size=1)


if __name__ == "__main__":
    unittest.main()
