"""Sampling defaults, request plumbing, reproducibility, and cache isolation."""

import argparse
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import torch

from experiment.batch import run_command
from experiment.generations import generation_log
from experiment.inference import add_arguments, settings
from experiment.models import load_frozen_lm
from experiment.test_scores import CachedSummarizer
from experiment.vllm_worker import serve
from test_generations import frozen_lm
from test_vllm import backend


class SamplingTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(redirect_stdout(io.StringIO()))

    def test_new_paper_defaults_and_explicit_overrides_keep_saved_runs_greedy(self):
        parser = argparse.ArgumentParser()
        add_arguments(parser)
        fresh = vars(parser.parse_args([]))
        self.assertEqual(settings(dict(fresh, protocol="plus-paper"))["summary_temperature"], 1.0)
        self.assertEqual(settings(fresh)["summary_temperature"], 0.0)
        self.assertEqual(settings({"protocol": "plus-paper"})["summary_temperature"], 0.0)
        self.assertEqual(settings(fresh)["reflection_temperature"], 1.0)
        self.assertEqual(settings({"protocol": "plus-paper"})["reflection_temperature"], 0.0)
        explicit = vars(parser.parse_args(["--summary-temperature", "0", "--summary-top-p", "0.9",
                                          "--summary-top-k", "20"]))
        configured = settings(dict(explicit, protocol="plus-paper"))
        self.assertEqual([configured[key] for key in ("summary_temperature", "summary_top_p", "summary_top_k")],
                         [0.0, 0.9, 20])
        reflection = settings(vars(parser.parse_args(["--reflection-temperature", "0.8", "--reflection-top-p", "0.9",
                                                      "--reflection-top-k", "30"])))
        self.assertEqual([reflection[key] for key in ("reflection_temperature", "reflection_top_p", "reflection_top_k")],
                         [0.8, 0.9, 30])
        command = run_command({})
        self.assertEqual(command[command.index("--summary-temperature") + 1], "0.0")

    def test_invalid_sampling_fails_before_model_loading(self):
        for name, values in (("reflection_temperature", [-1, float("nan"), float("inf"), True]),
                             ("reflection_top_p", [0, -1, 1.1, float("nan"), True]),
                             ("reflection_top_k", [0, -2, 1.5, True]),
                             ("summary_temperature", [-1, float("nan"), float("inf"), True]),
                             ("summary_top_p", [0, -1, 1.1, float("nan"), True]),
                             ("summary_top_k", [0, -2, 1.5, True])):
            for value in values:
                with self.subTest(name=name, value=value), self.assertRaises(ValueError):
                    settings({name: value})

    def test_both_backends_load_saved_sampling_and_seed(self):
        config = dict(summarizer="unused", max_input_tokens=100, summary_tokens=4,
                      summary_temperature=0.8, summary_top_p=0.9, summary_top_k=20, seed=43,
                      reflection_temperature=1.0, reflection_top_p=1.0, reflection_top_k=-1)
        for engine, target in (("transformers", "experiment.models.FrozenLM"),
                               ("vllm", "experiment.vllm_backend.VLLMFrozenLM")):
            with self.subTest(engine=engine), patch(target) as construct:
                load_frozen_lm(dict(config, generation_backend=engine))
            for key in ("summary_temperature", "summary_top_p", "summary_top_k", "seed",
                        "reflection_temperature", "reflection_top_p", "reflection_top_k"):
                self.assertEqual(construct.call_args.kwargs[key], config[key])

    def test_transformers_samples_reproducibly_without_consuming_training_rng(self):
        lm = frozen_lm("##Summary Brief answers.")
        lm.summary_sampling = dict(temperature=1.0, top_p=1.0, top_k=-1)
        lm.seed = 42
        draws = []

        def generate(**kwargs):
            draws.append(torch.rand(4))
            return torch.cat((kwargs["input_ids"], torch.tensor([[8, 2]])), dim=1)

        lm.model.generate.side_effect = generate
        before = torch.get_rng_state().clone()
        messages = [{"role": "user", "content": "history"}]
        with tempfile.TemporaryDirectory() as directory, generation_log(directory):
            lm.summarize(messages, "policy")
            lm.summarize(messages, "policy")
            self.assertTrue(torch.equal(before, torch.get_rng_state()))
            self.assertTrue(torch.equal(draws[0], draws[1]))
            parameters = lm.model.generate.call_args.kwargs
            self.assertTrue(parameters["do_sample"])
            self.assertEqual((parameters["temperature"], parameters["top_p"], parameters["top_k"]), (1, 1, 0))
            lm.seed = 43
            lm.summarize(messages, "policy")
            self.assertFalse(torch.equal(draws[0], draws[2]))
            records = [json.loads(line) for line in (Path(directory) / "generations.jsonl").read_text().splitlines()]
            self.assertEqual(records[0]["sampling"], records[1]["sampling"])
            self.assertNotEqual(records[0]["sampling"]["seed"], records[2]["sampling"]["seed"])
        lm._generate(messages, 4, reflection=True)
        self.assertFalse(lm.model.generate.call_args.kwargs["do_sample"])

    def test_vllm_summary_seeds_follow_prompts_and_legacy_reflection_stays_greedy(self):
        lm = backend()
        lm.summary_sampling = dict(temperature=1.0, top_p=1.0, top_k=-1)
        lm.seed = 42
        lm.tokenizer.side_effect = lambda texts, **kwargs: {"input_ids": [[ord(c) for c in text] for text in texts]}
        first, second = [[{"role": "user", "content": text}] for text in ("one", "two")]
        lm._generate_many([first, second], 4)
        original = lm.worker.request.call_args.args[0]["sampling"]
        self.assertTrue(all(row["temperature"] == 1.0 and row["top_p"] == 1.0 and row["top_k"] == -1
                            for row in original))
        self.assertNotEqual(original[0]["seed"], original[1]["seed"])
        lm._generate_many([second, first], 4)
        self.assertEqual(lm.worker.request.call_args.args[0]["sampling"], list(reversed(original)))
        lm._generate_many([first], 4)
        self.assertEqual(lm.worker.request.call_args.args[0]["sampling"], original[:1])
        lm._generate_many([first], 4, reflection=True)
        self.assertEqual(lm.worker.request.call_args.args[0]["sampling"],
                         [dict(temperature=0.0, top_p=1.0, top_k=-1, seed=None)])
        lm.seed = 43
        lm._generate_many([first], 4)
        self.assertNotEqual(lm.worker.request.call_args.args[0]["sampling"][0]["seed"], original[0]["seed"])

    def test_sampled_reflection_varies_attempts_replays_search_and_preserves_training_rng(self):
        policy = "Final policy:\n```\nCompare the historical choices.\n```"
        lm = frozen_lm(policy)
        lm.reflection_max_new_tokens = 4
        lm.reflection_sampling = dict(temperature=1.0, top_p=1.0, top_k=-1)
        lm.seed = 42
        draws = []

        def generate(**kwargs):
            draws.append(torch.rand(4))
            return torch.cat((kwargs["input_ids"], torch.tensor([[8, 2]])), dim=1)

        lm.model.generate.side_effect = generate
        before = torch.get_rng_state().clone()
        lm.reset_reflection(42)
        lm("same feedback")
        lm("same feedback")
        self.assertFalse(torch.equal(draws[0], draws[1]))
        self.assertTrue(torch.equal(before, torch.get_rng_state()))
        self.assertTrue(lm.model.generate.call_args.kwargs["do_sample"])
        lm.reset_reflection(42)
        lm("same feedback")
        self.assertTrue(torch.equal(draws[0], draws[2]))
        lm.reset_reflection(43)
        lm("same feedback")
        self.assertFalse(torch.equal(draws[0], draws[3]))

    def test_vllm_reflection_logs_the_seed_actually_submitted_and_changes_each_attempt(self):
        lm = backend([{"token_ids": [10, 2], "finish_reason": "stop"}] * 3)
        lm.seed = 42
        lm.reflection_sampling = dict(temperature=1.0, top_p=1.0, top_k=-1)
        with tempfile.TemporaryDirectory() as directory, generation_log(directory):
            lm.reset_reflection(42)
            lm("same feedback")
            lm("same feedback")
            lm.reset_reflection(42)
            lm("same feedback")
            records = [json.loads(line) for line in (Path(directory) / "generations.jsonl").read_text().splitlines()]
        submitted = [call.args[0]["sampling"][0] for call in lm.worker.request.call_args_list]
        self.assertEqual([row["sampling"] for row in records], submitted)
        self.assertEqual(submitted[0], submitted[2])
        self.assertNotEqual(submitted[0]["seed"], submitted[1]["seed"])
        self.assertTrue(all(row["temperature"] == 1.0 for row in submitted))

    def test_worker_passes_individual_sampling_parameters_and_preserves_stopping(self):
        engine, parameters = Mock(), Mock(side_effect=lambda **kwargs: kwargs)
        completion = Mock(token_ids=[8, 2], finish_reason="stop", stop_reason=2)
        engine.generate.return_value = [Mock(outputs=[completion]), Mock(outputs=[completion])]
        request = dict(prompts=[[1, 2], [1, 3]], max_new_tokens=256, eos_token_ids=[2, 3],
                       sampling=[dict(temperature=1.0, top_p=1.0, top_k=-1, seed=seed) for seed in (42, 43)])
        replies = io.StringIO()
        serve(engine, parameters, io.StringIO(json.dumps(request) + "\n"), replies)
        actual = engine.generate.call_args.args[1]
        for index, row in enumerate(actual):
            self.assertEqual(row, dict(request["sampling"][index], repetition_penalty=1.0,
                                       max_tokens=256, stop_token_ids=[2, 3], detokenize=False))
        self.assertEqual(len(json.loads(replies.getvalue())["outputs"]), 2)
        engine.reset_mock()
        request["sampling"].pop()
        replies = io.StringIO()
        with patch("experiment.vllm_worker.traceback.print_exc"):
            serve(engine, parameters, io.StringIO(json.dumps(request) + "\n"), replies)
        self.assertIn("one set of sampling parameters per prompt", json.loads(replies.getvalue())["error"])
        engine.generate.assert_not_called()

    def test_checkpoint_caches_separate_sampling_settings_and_sampled_seeds(self):
        config = dict(summarizer="unused", max_input_tokens=100, summary_tokens=4, seed=42)
        with tempfile.TemporaryDirectory() as directory, patch(
                "experiment.test_scores.generation_runtime_identity",
                return_value={"model_revision": "test-pinned", "packages": []}):
            def cache(**overrides):
                return CachedSummarizer(dict(config, **overrides), Path(directory), "cpu").path

            greedy = cache()
            sampled = cache(summary_temperature=1.0)
            self.assertNotEqual(greedy, sampled)
            self.assertNotEqual(sampled, cache(summary_temperature=1.0, seed=43))
            self.assertNotEqual(sampled, cache(summary_temperature=1.0, summary_top_p=0.9))
            self.assertNotEqual(sampled, cache(summary_temperature=1.0, summary_top_k=20))
            self.assertEqual(greedy, cache(seed=43))


if __name__ == "__main__":
    unittest.main()
