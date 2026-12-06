"""Official-test monitoring compares matched fixed/GEPA rows with optional none."""

import json
from pathlib import Path
import tempfile
import unittest

from experiment.test_status import report


class TestScoreStatusTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.output = self.root / "test-output"
        self.output.mkdir()

    def write_runs(self, methods):
        sources = []
        for method, values in methods.items():
            source = self.root / "comparison" / f"{method}-42"
            source.mkdir(parents=True)
            (source / "config.json").write_text(json.dumps({"method": method, "seed": 42}))
            (source / "split.json").write_text("{}")
            sources.append(str(source))
            destination = self.output / source.parent.name / source.name
            destination.mkdir(parents=True)
            rows = [{"example_id": identity, "accuracy": accuracy,
                     "probability": .75 if accuracy else .25}
                    for identity, accuracy in values]
            (destination / "predictions.jsonl").write_text(
                "".join(json.dumps(row) + "\n" for row in rows))
        (self.output / "plan.json").write_text(json.dumps({"runs": sources}))

    def test_fixed_gepa_partial_scores_use_only_shared_examples(self):
        self.write_runs({"fixed": [("a", 0), ("b", 0), ("c", 1)],
                         "gepa": [("a", 1), ("b", 0)]})
        result = report(self.output)
        self.assertIn("fixed-42 [partial]", result)
        self.assertIn("gepa-42 [partial]", result)
        self.assertIn("MATCHED examples: comparison, seed 42, n=2", result)
        matched = result.split("MATCHED examples:", 1)[1]
        self.assertRegex(matched, r"fixed\s+0/2\s+accuracy=\s*0\.00%")
        self.assertRegex(matched, r"gepa\s+1/2\s+accuracy=\s*50\.00%")
        self.assertNotIn("none", matched)
        self.assertIn("GEPA minus fixed: +50.00 percentage points", matched)

    def test_three_method_comparison_retains_common_intersection(self):
        self.write_runs({"none": [("a", 1)],
                         "fixed": [("a", 0), ("b", 1)],
                         "gepa": [("a", 1), ("b", 0)]})
        (self.output / "comparison" / "fixed-42" / "metrics.json").write_text("{}")
        result = report(self.output)
        self.assertIn("fixed-42 [complete]", result)
        self.assertIn("MATCHED examples: comparison, seed 42, n=1", result)
        matched = result.split("MATCHED examples:", 1)[1]
        self.assertRegex(matched, r"none\s+1/1\s+accuracy=\s*100\.00%")
        self.assertRegex(matched, r"fixed\s+0/1\s+accuracy=\s*0\.00%")
        self.assertRegex(matched, r"gepa\s+1/1\s+accuracy=\s*100\.00%")
        self.assertIn("GEPA minus fixed: +100.00 percentage points", matched)

    def test_no_paired_delta_without_fixed(self):
        self.write_runs({"none": [("a", 0)], "gepa": [("a", 1)]})
        result = report(self.output)
        self.assertIn("gepa-42 [partial]", result)
        self.assertNotIn("MATCHED examples:", result)
        self.assertNotIn("GEPA minus fixed:", result)

    def test_paper_replay_json_is_visible_for_rollout_selection(self):
        self.write_runs({"fixed": [("a", 0)], "gepa": [("a", 1)]})
        destination = self.output / "comparison/gepa-42"
        rows = [json.loads(line) for line in (destination / "predictions.jsonl").read_text().splitlines()]
        (destination / "predictions.jsonl").unlink()
        (destination / "test-predictions.json").write_text(json.dumps(rows))
        (destination / "metrics.json").write_text("{}")
        source = self.root / "comparison/gepa-42"
        (source / "config.json").write_text(json.dumps({"method": "gepa", "seed": 42, "protocol": "plus-paper",
                                                       "selection_source": "rollout"}))
        (source / "split.json").write_text(json.dumps({"selection_source": "rollout"}))
        result = report(self.output)
        self.assertIn("gepa-42 [complete]", result)
        self.assertIn("accuracy=100.00%", result)
        self.assertNotIn("GEPA minus fixed:", result)  # The fixed arm used a development split.

    def test_paired_monitor_uses_saved_method_and_seed_instead_of_names(self):
        self.write_runs({"fixed": [("a", 0)], "gepa": [("a", 1)]})
        source = self.root / "comparison/gepa-42"
        (source / "config.json").write_text(json.dumps({"method": "fixed", "seed": 43}))
        self.assertNotIn("MATCHED examples", report(self.output))

    def test_prompts_follow_saved_method_not_directory_name(self):
        sources = []
        for name, method in (("prism-gepa-logp-3b-42", "gepa"), ("attempt-001", "gepa"),
                             ("gepa-shaped-fixed-42", "fixed"), ("gepa-42", None)):
            source = self.root / "runs" / name
            source.mkdir(parents=True)
            if method is not None:
                (source / "config.json").write_text(json.dumps({"method": method}))
            (source / "selected-instruction.txt").write_text(f"instruction from {name}\n")
            sources.append(str(source))
        (self.output / "plan.json").write_text(json.dumps({"runs": sources}))
        result = report(self.output, prompts=True)
        self.assertIn("instruction from prism-gepa-logp-3b-42", result)
        self.assertIn("instruction from attempt-001", result)
        self.assertNotIn("instruction from gepa-shaped-fixed-42", result)
        self.assertNotIn("instruction from gepa-42", result)
        self.assertEqual(result.count("SELECTED PROMPT:"), 2)


if __name__ == "__main__":
    unittest.main()
