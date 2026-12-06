"""Exercise batching, experiment boundaries and the isolated worker without a GPU."""

from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

import torch

from experiment.adapter import SummaryAdapter
from experiment.batch import make_plan, normalized_protocol, run_command
from experiment.generations import generation_context, generation_log
from experiment.models import load_frozen_lm
from experiment.search_adapter import SearchAdapter
from experiment.summary import SummaryOutputError
from experiment.vllm_backend import VLLMFrozenLM, Worker
from experiment.vllm_worker import serve
from test_adapter import Reward, example


def backend(outputs=None, size=3):
    lm = VLLMFrozenLM.__new__(VLLMFrozenLM)
    lm.device = torch.device("cpu")
    lm.max_input_tokens, lm.context_limit = 128, 256
    lm.summary_max_new_tokens = lm.reflection_max_new_tokens = 4
    lm.summary_batch_size = size
    lm.eos_token_ids = [2, 3]
    lm.summary_decoding = {"repetition_penalty": 1.05, "min_new_tokens": 1, "eos_token_id": 2}
    lm.tokenizer = Mock()
    lm.tokenizer.apply_chat_template.side_effect = lambda messages, **kw: json.dumps(messages)
    lm.tokenizer.side_effect = lambda texts, **kw: {"input_ids": [[7] * 6 for _ in texts]}
    lm.tokenizer.decode.side_effect = lambda ids, **kw: {
        8: "##Summary Brief answers.", 9: "##Summary\n",
        10: "Reasoning.\nFinal policy:\n```\nInfer supported preferences.\n```",
    }[ids[0]]
    lm.worker = Mock()
    pending = iter(outputs or [])
    def generate(request):
        return {"outputs": [next(pending, {"token_ids": [8, 2], "finish_reason": "stop"})
                            for _ in request["prompts"]]}
    lm.worker.request.side_effect = generate
    return lm


class VLLMTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(redirect_stdout(io.StringIO()))

    def test_batches_unique_cache_misses_and_preserves_ids_logging_and_rewards(self):
        lm, reward = backend(), Reward()
        adapter = SummaryAdapter(lm, reward)
        rows = [example("same", "a"), example("same", "b"), example("other", "c"), example("last", "d")]
        with tempfile.TemporaryDirectory() as directory, generation_log(directory):
            with generation_context(phase="search", round=2):
                result = adapter.evaluate(rows, {"summary_instructions": "policy"})
            reward.values = (3, 0)
            repeat = adapter.evaluate(rows, {"summary_instructions": "policy"})
            records = [json.loads(line) for line in (Path(directory) / "generations.jsonl").read_text().splitlines()]
        self.assertEqual([len(c.args[0]["prompts"]) for c in lm.worker.request.call_args_list], [3])
        self.assertEqual([row["example_id"] for row in result.outputs], ["a", "b", "c", "d"])
        self.assertEqual([row["margin"] for row in repeat.outputs], [3] * 4)
        self.assertEqual(len(reward.calls), 8)
        summaries = [r for r in records if r["kind"] == "summary"]
        self.assertEqual([r["example_id"] for r in summaries], ["a", "c", "d"])
        self.assertTrue(all(r["phase"] == "search" and r["round"] == 2 and r["ended_with_eos"] for r in summaries))
        self.assertEqual([r["cached"] for r in records if r["kind"] == "summary_use"],
                         [False, True, False, False, True, True, True, True])
        adapter.evaluate(rows[:1], {"summary_instructions": "new policy"})
        self.assertEqual(lm.worker.request.call_count, 2)

    def test_cached_rows_do_not_consume_submission_capacity(self):
        lm = backend(size=3)
        adapter = SummaryAdapter(lm, Reward())
        cached = example("cached", "cached")
        adapter.evaluate([cached], {"summary_instructions": "policy"})
        lm.worker.request.reset_mock()
        rows = [cached, example("a", "a"), cached, example("b", "b"),
                example("a", "a2"), example("c", "c"), example("d", "d")]
        result = adapter.evaluate(rows, {"summary_instructions": "policy"})
        self.assertEqual([len(c.args[0]["prompts"]) for c in lm.worker.request.call_args_list], [3, 1])
        self.assertEqual([r["example_id"] for r in result.outputs], [e.example_id for e in rows])

    def test_queue_and_scheduler_settings_are_independent_and_legacy_limits_survive(self):
        from argparse import ArgumentParser
        from experiment.inference import add_arguments, settings

        parser = ArgumentParser()
        add_arguments(parser)
        fresh = settings(vars(parser.parse_args(["--generation-backend", "vllm"])))
        self.assertEqual((fresh["summary_batch_size"], fresh["vllm_max_num_seqs"],
                          fresh["vllm_max_num_batched_tokens"]), (64, 8, 16384))
        old = {"generation_backend": "vllm", "summary_batch_size": 4}
        command = run_command(old)
        self.assertEqual(command[command.index("--vllm-max-num-seqs") + 1], "4")
        self.assertEqual(command[command.index("--vllm-max-num-batched-tokens") + 1], "8192")
        for key in ("summary_batch_size", "vllm_max_num_seqs", "vllm_max_num_batched_tokens"):
            for value in (0, -1, True, 1.5):
                with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                    settings({key: value})
        with self.assertRaises(ValueError):
            settings({"vllm_max_num_seqs": 16, "vllm_max_num_batched_tokens": 8})

    def test_invalid_summary_logs_whole_batch_and_rejects_candidate(self):
        lm = backend([{"token_ids": [9, 2], "finish_reason": "stop"},
                      {"token_ids": [8, 2], "finish_reason": "stop"}])
        base = SummaryAdapter(lm, Reward())
        search = SearchAdapter(base, "seed")
        rows = [example("bad", "bad-id"), example("valid", "good-id")]
        with tempfile.TemporaryDirectory() as directory, generation_log(directory):
            result = search.evaluate(rows, {"summary_instructions": "candidate"})
            records = [json.loads(line) for line in (Path(directory) / "generations.jsonl").read_text().splitlines()]
        self.assertEqual(result.scores, [base.invalid_score, base.invalid_score])
        self.assertEqual(search.rejected_instructions["candidate"]["failed_example_id"], "bad-id")
        self.assertEqual([r["valid"] for r in records if r["kind"] == "summary"], [False, True])
        self.assertEqual(base.reward_model.calls, [])

    def test_seed_output_and_execution_failures_stay_fatal(self):
        for error in (SummaryOutputError("bad"), RuntimeError("worker failed")):
            lm = backend()
            if isinstance(error, SummaryOutputError):
                lm.summarize_batch = Mock(return_value=[error])
            else:
                lm.worker.request.side_effect = error
            search = SearchAdapter(SummaryAdapter(lm, Reward()), "seed")
            with self.assertRaises(type(error)):
                search.evaluate([example()], {"summary_instructions": "seed"})
            self.assertFalse(search.rejected_instructions)

    def test_no_summary_control_never_calls_worker(self):
        lm = backend()
        SummaryAdapter(lm, Reward(), use_summary=False).evaluate([example()], {"summary_instructions": "seed"})
        lm.worker.request.assert_not_called()

    def test_context_failure_is_detected_before_any_batch_submission(self):
        lm = backend()
        lm.max_input_tokens = 5
        with self.assertRaisesRegex(ValueError, "No text was truncated"):
            lm.summarize(example().history_messages, "policy")
        lm.worker.request.assert_not_called()
        lm.max_input_tokens, lm.context_limit = 128, 9
        # Reflection skips the proposal instead of ending the run; nothing is submitted.
        self.assertEqual(lm("reflection"), "```\n\n```")
        lm.worker.request.assert_not_called()

    def test_reflection_uses_shared_eos_cap_and_policy_checks(self):
        policy = "```\nInfer supported preferences.\n```"
        cases = [([10, 3], "stop", policy),
                 ([10, 10, 10, 10], "length", policy),
                 ([10, 10, 10, 2], "stop", policy)]
        for ids, reason, expected in cases:
            lm = backend([{"token_ids": ids, "finish_reason": reason}])
            self.assertEqual(lm("feedback"), expected)
            request = lm.worker.request.call_args.args[0]
            self.assertEqual(request["eos_token_ids"], [2, 3])
            self.assertEqual(request["prompts"], [[7] * 6])
        lm = backend([{"token_ids": [10], "finish_reason": "stop"}])
        with self.assertRaisesRegex(RuntimeError, "without a configured EOS"):
            lm("feedback")

    def test_worker_runs_a_real_batch_with_explicit_greedy_parameters(self):
        engine = Mock()
        completion = Mock(token_ids=[8, 2], finish_reason="stop", stop_reason=2)
        engine.generate.return_value = [Mock(outputs=[completion]), Mock(outputs=[completion])]
        params = Mock()
        request = {"request_id": 7, "prompts": [[1, 2], [1, 3]], "max_new_tokens": 256, "eos_token_ids": [2, 3]}
        replies = io.StringIO()
        serve(engine, params, io.StringIO(json.dumps(request) + '\n{"shutdown": true}\n'), replies)
        self.assertEqual(engine.generate.call_args.args[0], [{"prompt_token_ids": [1, 2]}, {"prompt_token_ids": [1, 3]}])
        self.assertEqual(params.call_args.kwargs["temperature"], 0)
        self.assertEqual(params.call_args.kwargs["stop_token_ids"], [2, 3])
        self.assertEqual(len(json.loads(replies.getvalue())["outputs"]), 2)
        self.assertEqual(json.loads(replies.getvalue())["request_id"], 7)

    def test_worker_pipe_handshake_failure_and_cleanup(self):
        with tempfile.TemporaryDirectory() as directory:
            python = Path(directory) / "fake-worker"
            python.write_text(f"#!{sys.executable}\n" +
                              "import sys,json\nconfig=json.loads(sys.stdin.readline())\n"
                              "print(json.dumps({'request_id':config['request_id'],"
                              "'ready':True,'versions':{'vllm':'test'}}),flush=True)\n"
                              "for line in sys.stdin:\n"
                              " request=json.loads(line)\n"
                              " print(json.dumps({'request_id':request['request_id'],"
                              "'error':'intentional test failure'}),flush=True)\n")
            python.chmod(0o755)
            worker = Worker(python, {}, Path(directory) / "worker.log", timeout=5)
            process = worker.process
            try:
                self.assertEqual(worker.versions, {"vllm": "test"})
                with self.assertRaisesRegex(RuntimeError, "intentional test failure"):
                    worker.request({})
            finally:
                worker.close()
            self.assertIsNotNone(process.poll())
            self.assertTrue(worker.log.closed)
            worker.close()

    def test_worker_failures_close_pipe_and_prevent_stale_response_retries(self):
        # Real CPU child: test the pipe deadline, response association and GEPA's
        # potential retry without importing or initializing vLLM.
        script = '''import json, sys, time
config = json.loads(sys.stdin.readline())
print(json.dumps({'request_id': config['request_id'], 'ready': True, 'versions': {}}), flush=True)
for line in sys.stdin:
    request = json.loads(line)
    with open(config['requests'], 'a') as handle:
        handle.write(str(request['request_id']) + '\\n')
    mode = request.get('mode', 'ok')
    if mode == 'partial':
        sys.stdout.write('{"request_id":')
        sys.stdout.flush()
    if mode in ('timeout', 'partial'):
        time.sleep(10)
    if mode == 'eof':
        break
    if mode == 'malformed':
        print('not JSON', flush=True)
        continue
    response = {'request_id': request['request_id'], 'value': request.get('value')}
    if mode == 'stale':
        response['request_id'] -= 1
    elif mode == 'missing_id':
        del response['request_id']
    print(json.dumps(response), flush=True)
'''
        for mode in ('timeout', 'partial', 'stale', 'missing_id', 'malformed', 'eof'):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as directory:
                python = Path(directory) / 'fake-worker'
                python.write_text(f'#!{sys.executable}\n' + script)
                python.chmod(0o755)
                requests = Path(directory) / 'requests.txt'
                worker = Worker(python, {'requests': str(requests)}, Path(directory) / 'worker.log', timeout=5)
                self.addCleanup(worker.close)
                process = worker.process
                for value in ('first', 'second'):
                    self.assertEqual(worker.request({'value': value})['value'], value)
                worker.timeout = 0.1
                with self.assertRaisesRegex(RuntimeError, 'communication failed'):
                    worker.request({'mode': mode})
                self.assertIsNone(worker.process)
                self.assertIsNotNone(process.poll())
                self.assertTrue(worker.log.closed)
                with self.assertRaisesRegex(RuntimeError, 'worker is closed'):
                    worker.request({'value': 'must not receive a late reply'})
                self.assertEqual(requests.read_text().splitlines(), ['1', '2', '3'])

    def test_worker_deadline_covers_a_full_request_pipe(self):
        with tempfile.TemporaryDirectory() as directory:
            python = Path(directory) / "worker"
            python.write_text(f"#!{sys.executable}\n" +
                              "import json, sys, time\n"
                              "config = json.loads(sys.stdin.readline())\n"
                              "print(json.dumps(dict(request_id=config['request_id'], ready=True, versions={})), flush=True)\n"
                              "time.sleep(4)\n")
            python.chmod(0o755)
            worker = Worker(python, {}, Path(directory) / "worker.log", timeout=5)
            self.addCleanup(worker.close)
            worker.timeout = 0.1
            with self.assertRaisesRegex(RuntimeError, "while sending a request"):
                worker.request({"prompt": "x" * (2 * 1024 * 1024)})
            self.assertIsNone(worker.process)

    def test_worker_startup_requires_matching_request_id(self):
        with tempfile.TemporaryDirectory() as directory:
            python = Path(directory) / 'fake-worker'
            python.write_text(f'#!{sys.executable}\n' +
                              "import json,sys\njson.loads(sys.stdin.readline())\n"
                              "print(json.dumps({'request_id':99,'ready':True,'versions':{}}),flush=True)\n")
            python.chmod(0o755)
            with self.assertRaisesRegex(RuntimeError, 'request ID does not match 0'):
                Worker(python, {}, Path(directory) / 'worker.log', timeout=5)

    def test_plans_save_backend_and_old_plans_remain_transformers(self):
        self.assertEqual(normalized_protocol({"epochs": 1})["generation_backend"], "transformers")
        plan = make_plan(Path("/tmp/unused-vllm-plan"), generation={"generation_backend": "vllm", "summary_batch_size": 4})
        for spec in plan["runs"]:
            config = spec["config"]
            self.assertEqual(config["generation_backend"], "vllm")
            command = run_command(config)
            self.assertEqual(command[command.index("--summary-batch-size") + 1], "4")
        for generation in ({"summary_batch_size": 0}, {"vllm_memory_fraction": 1}, {"generation_backend": "bad"}):
            with self.assertRaises(ValueError):
                make_plan(Path("/tmp/unused-vllm-plan"), generation=generation)

    def test_saved_config_selects_backend_without_loading_training_model(self):
        config = {"summarizer": "model", "max_input_tokens": 16000, "summary_tokens": 256,
                  "generation_backend": "vllm", "summary_batch_size": 4, "seed": 43}
        with patch("experiment.vllm_backend.VLLMFrozenLM") as construct:
            load_frozen_lm(config, output=Path("/tmp/run"))
        self.assertEqual(construct.call_args.kwargs["seed"], 43)
        self.assertEqual(construct.call_args.kwargs["batch_size"], 4)
        self.assertEqual(construct.call_args.kwargs["max_num_seqs"], 4)
        self.assertEqual(construct.call_args.kwargs["max_num_batched_tokens"], 8192)
        self.assertEqual(construct.call_args.kwargs["reflection_max_new_tokens"], 2048)
        self.assertEqual(construct.call_args.kwargs["summary_task_version"], "legacy")
        config.update(summary_batch_size=64, vllm_max_num_seqs=8, vllm_max_num_batched_tokens=32768)
        with patch("experiment.vllm_backend.VLLMFrozenLM") as construct:
            load_frozen_lm(config)
        self.assertEqual(construct.call_args.kwargs["batch_size"], 64)
        self.assertEqual(construct.call_args.kwargs["max_num_seqs"], 8)
        self.assertEqual(construct.call_args.kwargs["max_num_batched_tokens"], 32768)

    def test_fixed_task_uses_same_prompt_and_logs_compliance_in_both_backends(self):
        from experiment.summary import PLUS_SUMMARY_TASK
        from test_generations import frozen_lm

        hf, vllm = frozen_lm("##Summary Brief answers."), backend()
        for lm in (hf, vllm):
            lm.summary_protocol, lm.summary_task_version = "plus", "fixed-v1"
        history = example().history_messages
        self.assertEqual(hf._summary_messages(history, "Infer preferences."),
                         vllm._summary_messages(history, "Infer preferences."))
        self.assertTrue(hf._summary_messages(history, "Infer preferences.")[0]["content"].endswith(PLUS_SUMMARY_TASK))
        with tempfile.TemporaryDirectory() as directory, generation_log(directory):
            hf.summarize(history, "Infer preferences.")
            vllm.summarize_batch([history], "Infer preferences.", contexts=[{}])
            records = [json.loads(line) for line in (Path(directory) / "generations.jsonl").read_text().splitlines()]
        self.assertEqual(records[0]["compliance"], records[1]["compliance"])
        self.assertTrue(records[0]["compliance"]["under_50_words"])
        for engine, target in (("transformers", "experiment.models.FrozenLM"),
                               ("vllm", "experiment.vllm_backend.VLLMFrozenLM")):
            with patch(target) as construct:
                load_frozen_lm(dict(summarizer="model", protocol="plus-paper", generation_backend=engine,
                                    summary_task_version="fixed-v1", max_input_tokens=1000, summary_tokens=256))
            self.assertEqual(construct.call_args.kwargs["summary_task_version"], "fixed-v1")

    def test_100_word_compliance_and_untrimmed_outputs_in_both_backends(self):
        from test_generations import frozen_lm

        for words in (49, 50, 99, 100):
            with self.subTest(words=words):
                summary = " ".join(["preference"] * words)
                raw = "##Summary " + summary
                hf, vllm = frozen_lm(raw), backend()
                vllm.tokenizer.decode.side_effect = lambda *args, **kwargs: raw
                for lm in (hf, vllm):
                    lm.summary_protocol, lm.summary_task_version = "plus", "fixed-100-v1"
                history = example().history_messages
                self.assertEqual(hf._summary_messages(history, "policy"), vllm._summary_messages(history, "policy"))
                self.assertIn("under 100 words", hf._summary_messages(history, "policy")[0]["content"])
                with tempfile.TemporaryDirectory() as directory, generation_log(directory):
                    self.assertEqual(hf.summarize(history, "policy"), summary)
                    self.assertEqual(vllm.summarize_batch([history], "policy", contexts=[{}]), [summary])
                    records = [json.loads(line) for line in (Path(directory) / "generations.jsonl").read_text().splitlines()]
                for record in records:
                    self.assertEqual(record["compliance"]["summary_word_limit"], 100)
                    self.assertEqual(record["compliance"]["under_100_words"], words < 100)
                    self.assertEqual(record["compliance"]["under_word_limit"], words < 100)

    def test_checkpoint_scoring_uses_saved_engine_and_separates_disk_caches(self):
        from experiment.test_scores import CachedSummarizer

        config = {"summarizer": "model", "max_input_tokens": 128, "summary_tokens": 4,
                  "generation_backend": "vllm", "summary_batch_size": 3}
        with tempfile.TemporaryDirectory() as directory, patch(
                "experiment.test_scores.generation_runtime_identity",
                return_value={"model_revision": "test-pinned", "packages": []}):
            lm = backend()
            directory = Path(directory)
            cached = CachedSummarizer(config, directory, "cuda")
            hf = CachedSummarizer(dict(config, generation_backend="transformers"), directory, "cuda")
            self.assertNotEqual(cached.path, hf.path)
            rows = [example("a", "a"), example("b", "b")]
            with patch("experiment.models.load_frozen_lm", return_value=lm) as load:
                values = list(SummaryAdapter(cached, None).summarize_examples(rows, "policy"))
            self.assertEqual(load.call_args.args[0]["generation_backend"], "vllm")
            self.assertEqual(len(lm.worker.request.call_args.args[0]["prompts"]), 2)
            cached.close()
            lm.worker.close.assert_called_once()
            restored = CachedSummarizer(config, directory, "cuda")
            with patch("experiment.models.load_frozen_lm", side_effect=AssertionError("Must reuse disk cache")):
                self.assertEqual(list(SummaryAdapter(restored, None).summarize_examples(rows, "policy")), values)


if __name__ == "__main__":
    unittest.main()
