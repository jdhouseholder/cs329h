"""Check that scheduler comparisons time the same uncached workload."""

import argparse
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock

spec = importlib.util.spec_from_file_location(
    "generation_benchmark", Path(__file__).resolve().parents[1] / "scripts/benchmark-small-vllm.py")
benchmark = importlib.util.module_from_spec(spec)
spec.loader.exec_module(benchmark)


class ThroughputBenchmarkTests(unittest.TestCase):
    def test_engine_comparison_checks_saved_training_data_order_and_history(self):
        from experiment.benchmark_generation import verify_training_split

        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory)
            output = source / "benchmark"
            output.mkdir()
            split = {"train_source_sha256": "original", "train_ids": ["a", "b"], "history": {"sha256": "bundle"}}
            (source / "split.json").write_text(json.dumps(split))
            for changes in ({"train_source_sha256": "changed"}, {"train_ids": ["b", "a"]},
                            {"history": {"sha256": "changed"}}):
                (output / "split.json").write_text(json.dumps(split | changes))
                with self.assertRaisesRegex(ValueError, "differ"):
                    verify_training_split(source, output)
            (output / "split.json").write_text(json.dumps(split))
            verify_training_split(source, output)

    def test_larger_submission_keeps_all_work_in_one_engine_call(self):
        rows = [{"prompt_token_ids": [i], "example_id": str(i)} for i in range(1, 18)]
        packet = {"warmup": {"prompt_token_ids": [0], "example_id": "0"}, "examples": rows}
        for size, lengths in ((8, [1, 8, 8, 1]), (64, [1, 17])):
            engine = Mock()
            engine.generate.side_effect = lambda prompts, *args, **kwargs: prompts
            outputs, seconds = benchmark.timed_generation(engine, {str(i): i for i in range(18)}, packet, size)
            self.assertEqual(outputs, [{"prompt_token_ids": row["prompt_token_ids"]} for row in rows])
            self.assertEqual([value for call in engine.generate.call_args_list for value in call.args[1]], list(range(18)))
            self.assertEqual([len(c.args[0]) for c in engine.generate.call_args_list], lengths)
            self.assertGreaterEqual(seconds, 0)

    def test_configuration_validates_gpu_limits_separately_from_queue(self):
        self.assertEqual(benchmark.parse_case("64:8:16384"), (64, 8, 16384))
        for invalid in ("0:8:16384", "64:16:8", "1:2", "1:2:three", "1:2:3:4"):
            with self.subTest(invalid=invalid), self.assertRaises(argparse.ArgumentTypeError):
                benchmark.parse_case(invalid)

    def test_repeated_trials_reset_cache_and_accept_pinned_v1_return_value(self):
        engine = Mock()
        engine.reset_prefix_cache.return_value = None
        engine.generate.side_effect = lambda prompts, *args, **kwargs: prompts
        packet = {"warmup": {"prompt_token_ids": [0], "example_id": "0"}, "examples": [{"prompt_token_ids": [1], "example_id": "1"}]}
        outputs, timings = benchmark.repeated_generation(engine, {"0": 0, "1": 1}, packet, 64, 2)
        self.assertEqual(outputs, [{"prompt_token_ids": [1]}])
        self.assertEqual(len(timings), 2)
        self.assertEqual([call[0] for call in engine.mock_calls],
                         ["reset_prefix_cache", "generate", "generate"] * 2)
        engine.reset_prefix_cache.return_value = False
        with self.assertRaisesRegex(RuntimeError, "clear prefix cache"):
            benchmark.repeated_generation(engine, {"0": 0, "1": 1}, packet, 64, 1)
