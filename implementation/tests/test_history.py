"""Saved history bundles must preserve persona preferences and evaluation boundaries."""

import argparse
from contextlib import redirect_stdout
from dataclasses import asdict, replace
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from experiment.data import Pair
from experiment.history import HistoryBundle, directed_key, file_hash, render_history, saved_history_bundle, text_hash
from experiment.run import prepare
from test_data import example


def with_history(row, *pairs):
    return replace(row, history=render_history(row, pairs))


def bundle_for(rows, *, split=None, settings=None):
    pairs = {directed_key(p): asdict(p) for row in rows for p in row.history_pairs}
    return {
        "version": 1, "mode": "expanded_uf_p2", "settings": settings or {}, "split": split or {},
        "seed_instruction_sha256": text_hash(rows[0].seed_instruction), "statistics": {}, "budget": {},
        "pool_info": {"blocked_target_prompts": []}, "pairs": pairs,
        "persona_pairs": {str(row.label): sorted(directed_key(p) for r in rows if r.label == row.label for p in r.history_pairs)
                          for row in rows},
        "rows": {row.example_id: {"persona": str(row.label), "released_history_sha256": text_hash(row.history),
                                  "pair_ids": [directed_key(p) for p in row.history_pairs]} for row in rows},
    }


class HistoryTests(unittest.TestCase):
    def test_bundle_preserves_opposite_preferences_and_rejects_swapped_personas(self):
        a = with_history(example(1), Pair("shared", "a", "b"))
        b = replace(with_history(example(2), Pair("shared", "b", "a")), label=8)
        value = bundle_for([a, b])
        bundle = HistoryBundle(value)
        restored = bundle.apply([a, b])
        self.assertEqual(restored, [a, b])
        value["rows"][a.example_id]["pair_ids"] = value["rows"][b.example_id]["pair_ids"]
        with self.assertRaisesRegex(ValueError, "another persona"):
            HistoryBundle(value).apply([a])

    def test_bundle_rejects_source_drift_leaks_duplicates_and_snapshot_changes(self):
        row = example(1)
        value = bundle_for([row])
        bundle = HistoryBundle(value)
        with self.assertRaisesRegex(ValueError, "changed released history"):
            bundle.apply([replace(row, history=row.history + "\n")])
        value["pool_info"]["blocked_target_prompts"] = [row.history_pairs[0].prompt]
        with self.assertRaisesRegex(ValueError, "excluded target"):
            HistoryBundle(value).apply([row])
        value["pool_info"]["blocked_target_prompts"] = []
        value["rows"][row.example_id]["pair_ids"] *= 2
        with self.assertRaisesRegex(ValueError, "duplicate"):
            HistoryBundle(value).apply([row])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "history-bundle.json"
            path.write_text(json.dumps(bundle_for([row])))
            metadata = {"history": {"sha256": file_hash(path)}}
            self.assertEqual(saved_history_bundle(Path(directory), metadata).apply([row]), [row])
            path.write_text(path.read_text() + "\n")
            with self.assertRaisesRegex(ValueError, "bundle changed"):
                saved_history_bundle(Path(directory), metadata)

    def test_prepare_snapshots_expanded_histories_without_changing_target_pairs_or_row_ids(self):
        training = [example(i) for i in range(30)]
        testing = [replace(example(100), example_id="uf-p-2/test/1")]
        args = argparse.Namespace(dataset="uf-p-2", seed=42, split_seed=42,
                                  validation_fraction=0.2, train_limit=5, validation_limit=3)
        with tempfile.TemporaryDirectory() as directory, redirect_stdout(io.StringIO()):
            root = Path(directory)
            original, expanded = root / "original", root / "expanded"
            original.mkdir()
            expanded.mkdir()
            with patch("experiment.run.load_examples", side_effect=[training, testing]), \
                    patch("experiment.run.fingerprint", return_value="source"):
                train, validation, test, _ = prepare(args, original)
            split = json.loads((original / "split.json").read_text())
            value = bundle_for(train + validation + test, split=split, settings={"dataset": "uf-p-2"})
            extra = Pair("additional evidence", "good", "bad")
            key = directed_key(extra)
            value["pairs"][key] = asdict(extra)
            value["persona_pairs"]["4"].append(key)
            for entry in value["rows"].values():
                entry["pair_ids"].append(key)
            path = root / "input-bundle.json"
            path.write_text(json.dumps(value))
            args.history_bundle = str(path)
            with patch("experiment.run.load_examples", side_effect=[training, testing]), \
                    patch("experiment.run.fingerprint", return_value="source"):
                new_train, new_validation, new_test, _ = prepare(args, expanded)
            before, after = train + validation + test, new_train + new_validation + new_test
            self.assertEqual([e.example_id for e in before], [e.example_id for e in after])
            for old, new in zip(before, after):
                self.assertEqual(replace(new, history=old.history), old)
                self.assertEqual(len(new.history_pairs), 2)
            self.assertEqual((expanded / "history-bundle.json").read_bytes(), path.read_bytes())
            self.assertIn("history", json.loads((expanded / "split.json").read_text()))


if __name__ == "__main__":
    unittest.main()
