"""PLUS summary decoding and effective vLLM EOS handling, without GPU inference."""

from contextlib import redirect_stdout
import io
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import ANY, Mock, patch

import torch
from openrlhf.models.actor import Actor
from transformers import AutoTokenizer

from experiment.generations import generation_log
from experiment.models import FrozenLM, local_model_path, reward_messages
from experiment.summary import build_plus_summary_messages, decode_plus_summary, normalize_plus_summary, seed_guidance
from experiment.vllm_backend import VLLMFrozenLM
from experiment.vllm_worker import serve
from test_generations import frozen_lm
from test_models import write_tiny_model
from test_vllm import backend


ROOT = Path(__file__).resolve().parents[1]


class PlusDecodingTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(redirect_stdout(io.StringIO()))

    def test_marker_extraction_matches_plus_on_released_prompt_and_generated_turn(self):
        # The Qwen chat template inserts the role after the released prompt's
        # final marker. Both real PLUS training and evaluation use this maker.
        prefix = "Start your response with ##Summary\nassistant\n"
        for raw in ("assistant behavior varies", "  assistant  ", "", "  concise",
                    "##Summary first ##Summaryassistant last", "##Summary last ##Summary"):
            with self.subTest(raw=raw):
                expected = (prefix + raw).split("##Summary")[-1].strip().removeprefix("assistant").strip()
                self.assertEqual(normalize_plus_summary(raw), expected)
        self.assertEqual(normalize_plus_summary("assistant behavior varies", preserve_unmarked_assistant=False),
                         "behavior varies")

    def test_both_engines_replace_only_capped_plus_summary_final_token(self):
        ids = [7, 8, 9, 10]
        # Use the actual vendored actor as the reference, with one prompt token.
        sequences = torch.tensor([[1, *ids]])
        processed, _, _ = Actor.process_sequences(None, sequences, 1, eos_token_id=2, pad_token_id=0)
        expected_capped = " ".join(str(t) for t in processed[0, 1:].tolist() if t != 2)
        self.assertEqual(expected_capped, "7 8 9")
        hf = frozen_lm("", output_ids=ids)
        hf.model.generation_config.repetition_penalty = 1.05
        vl = backend()
        vl.worker.request.side_effect = lambda request: {
            "outputs": [{"token_ids": ids, "finish_reason": "length"}]}
        for lm in (hf, vl):
            lm.summary_protocol = "plus"
            lm.tokenizer.decode.side_effect = lambda tokens, **kw: " ".join(str(int(t)) for t in tokens)
            history = [{"role": "user", "content": "history"}]
            for corrected, expected in ((True, expected_capped), (False, "7 8 9 10")):
                with self.subTest(backend=type(lm).__name__, corrected=corrected):
                    lm.plus_actor_postprocessing = corrected
                    with tempfile.TemporaryDirectory() as directory, generation_log(directory):
                        self.assertEqual(lm.summarize(history, "policy"), expected)
                        record = json.loads((Path(directory) / "generations.jsonl").read_text())
                        self.assertTrue(record["output_capped"])
                        self.assertFalse(record["ended_with_eos"])
                        self.assertEqual(record["generated_tokens"], 4)
                        if corrected:
                            self.assertEqual(record["sampled_output"], "7 8 9 10")
                            self.assertTrue(record["replaced_final_token_with_eos"])
            lm.plus_actor_postprocessing = True
            self.assertEqual(lm._decode_generation(ids, 4, ended_with_eos=False, reflection=True), "7 8 9 10")

    def test_full_sequence_extraction_matches_plus_actor_with_pinned_tokenizer_and_fixed_tasks(self):
        try:
            snapshot = local_model_path("Qwen/Qwen2.5-3B-Instruct")
        except FileNotFoundError as error:
            self.skipTest(str(error))
        tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
        history = [{"role": "user", "content": "My past preference includes a literal ##Summary marker."}]
        for task in ("fixed-v1", "fixed-prism-v1"):
            messages = build_plus_summary_messages(history, seed_guidance(task), task)
            prompt = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True)
            for raw, capped in (("", False), ("unmarked", False), ("assistant behavior varies", False),
                                ("##Summary", False), ("##Summary first ##Summary final", False),
                                ("##Summary last ##Summary", False), ("unmarked trailing token", True)):
                with self.subTest(task=task, raw=raw, capped=capped):
                    completion = tokenizer.encode(raw, add_special_tokens=False)
                    if not capped:
                        completion.append(tokenizer.eos_token_id)
                    cap = len(completion) if capped else 256
                    tokens, _, _ = Actor.process_sequences(None, torch.tensor([[*prompt, *completion]]),
                                                           len(prompt), tokenizer.eos_token_id, tokenizer.pad_token_id)
                    expected = tokenizer.batch_decode(tokens, skip_special_tokens=True)[0]
                    expected = expected.split("##Summary")[-1].strip().removeprefix("assistant").strip()
                    actual = decode_plus_summary(tokenizer, prompt, completion, max_new_tokens=cap,
                                                 eos_token_id=tokenizer.eos_token_id)
                    self.assertEqual(actual, expected)
                    if raw in ("", "unmarked", "assistant behavior varies"):
                        self.assertEqual(actual, (".\nassistant\n" + raw).strip())

    def test_hf_and_vllm_pass_prompt_and_completion_ids_to_extraction_and_log_raw_draw(self):
        hf = frozen_lm("", output_ids=[8, 2])
        hf.model.generation_config.repetition_penalty = 1.05
        vl = backend()
        history = [{"role": "user", "content": "history"}]
        for lm in (hf, vl):
            lm.summary_protocol, lm.summary_extraction = "plus", "plus_full_sequence"
            lm.plus_actor_postprocessing = True
            lm.tokenizer.eos_token_id = 2
            lm.tokenizer.decode.side_effect = lambda ids, **kw: (
                "##Summary.\nassistant\nunmarked" if int(ids[0]) != 8 else "unmarked")
            with self.subTest(backend=type(lm).__name__), tempfile.TemporaryDirectory() as directory:
                with generation_log(directory):
                    if lm is vl:
                        value, = lm.summarize_batch([history], "policy", contexts=[{}])
                    else:
                        value = lm.summarize(history, "policy")
                self.assertEqual(value, ".\nassistant\nunmarked")
                record = json.loads((Path(directory) / "generations.jsonl").read_text())
                self.assertEqual((record["raw_output"], record["summary"], record["completion_token_ids"]),
                                 ("unmarked", value, [8, 2]))
                self.assertFalse(record["compliance"]["marker_present"])

    def test_hf_summary_matches_plus_overrides_and_reflection_keeps_original_settings(self):
        lm = frozen_lm("##Summary Brief answers.")
        lm.summary_protocol = "plus"
        lm.model.generation_config.eos_token_id = [2, 3]
        lm.model.generation_config.repetition_penalty = 1.05
        lm.summary_sampling = lm.reflection_sampling = {"temperature": 1.0, "top_p": 1.0, "top_k": -1}
        messages = [{"role": "user", "content": "history"}]
        with tempfile.TemporaryDirectory() as directory, generation_log(directory):
            lm.summarize(messages, "Infer preferences.")
            actual = lm.model.generate.call_args.kwargs
            self.assertEqual({key: actual[key] for key in ("repetition_penalty", "min_new_tokens", "eos_token_id")},
                             {"repetition_penalty": 1.05, "min_new_tokens": 1, "eos_token_id": 2})
            self.assertEqual((actual["temperature"], actual["top_p"], actual["top_k"]), (1.0, 1.0, 0))
            record = json.loads((Path(directory) / "generations.jsonl").read_text().splitlines()[0])
            self.assertEqual(record["decoding"],
                             {"repetition_penalty": 1.05, "min_new_tokens": 1, "eos_token_id": 2})
            lm._generate(messages, 4, reflection=True)
            actual = lm.model.generate.call_args.kwargs
            self.assertEqual((actual["repetition_penalty"], actual["eos_token_id"]), (1.0, [2, 3]))
            self.assertNotIn("min_new_tokens", actual)
        lm.tokenizer.decode.assert_called_with(ANY, skip_special_tokens=True)

    def test_vllm_worker_receives_exact_summary_and_reflection_decoding(self):
        lm = backend()
        lm.summary_protocol = "plus"
        messages = [[{"role": "user", "content": "history"}]]
        for reflection, expected in ((False, (1.05, 1, [2])), (True, (1.0, 0, [2, 3]))):
            lm._generate_many(messages, 4, reflection=reflection)
            request = lm.worker.request.call_args.args[0]
            engine = Mock()
            engine.generate.return_value = [Mock(outputs=[Mock(token_ids=[8, 2], finish_reason="stop", stop_reason=2)])]
            replies = io.StringIO()
            serve(engine, lambda **kwargs: kwargs, io.StringIO(json.dumps(request) + "\n"), replies)
            actual = engine.generate.call_args.args[1][0]
            self.assertEqual(tuple(actual[key] for key in ("repetition_penalty", "min_tokens", "stop_token_ids")), expected)
            self.assertEqual((actual["max_tokens"], actual["detokenize"]), (4, False))
            self.assertNotIn("error", json.loads(replies.getvalue()))
        # The alternate model EOS remains an ordinary summary token, but can end reflection.
        result = ([1], {"token_ids": [8, 3], "finish_reason": "stop"}, 0.1)
        with self.assertRaisesRegex(RuntimeError, "without a configured EOS"):
            lm._finish(result, 4)
        lm._finish(result, 4, reflection=True)

    def test_paper_load_records_resolved_decoding_and_pins_vllm_engine_config(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            model = path / "model"
            write_tiny_model(model)
            (model / "generation_config.json").write_text(json.dumps({
                "eos_token_id": [2, 3], "repetition_penalty": 1.05}))
            expected = {"repetition_penalty": 1.05, "min_new_tokens": 1, "eos_token_id": 2}
            hf = FrozenLM(str(model), device="cpu", summary_protocol="plus")
            self.assertEqual(hf.backend_metadata["summary_decoding"], expected)
            with patch("experiment.vllm_backend.Worker") as worker:
                worker.return_value.versions = {"vllm": "fixture"}
                lm = VLLMFrozenLM(str(model), summary_protocol="plus", output=path / "run")
            config = worker.call_args.args[1]
            pinned = Path(config["generation_config"]) / "generation_config.json"
            self.assertEqual(json.loads(pinned.read_text()), {"eos_token_id": 2})
            self.assertEqual(config["summary_eos_token_ids"], [2])
            self.assertEqual(config["reflection_eos_token_ids"], [2, 3])
            self.assertEqual(lm.backend_metadata["summary_decoding"], expected)

    def test_installed_vllm_effective_stop_sets_reject_original_extra_summary_eos(self):
        python = ROOT / ".venv-vllm/bin/python"
        if not python.is_file():
            self.skipTest("Optional isolated vLLM environment is not installed")
        script = '''
import json, tempfile
from pathlib import Path
from types import SimpleNamespace
from vllm import SamplingParams
from vllm.config import ModelConfig
from experiment.vllm_worker import validate_stop_tokens
with tempfile.TemporaryDirectory() as directory:
    path = Path(directory) / "generation_config.json"
    for eos, valid in (([151645, 151643], False), (151645, True)):
        path.write_text(json.dumps({"eos_token_id": eos}))
        model = SimpleNamespace(generation_config=directory, trust_remote_code=False)
        generation_config = ModelConfig.try_get_generation_config(model)
        for model_eos in (None, 151645):
            try:
                validate_stop_tokens(SamplingParams, generation_config,
                    summary_eos_token_ids=[151645], reflection_eos_token_ids=[151645, 151643],
                    model_eos_token_id=model_eos)
            except ValueError:
                assert not valid
            else:
                assert valid
print("Effective summary/reflection stop sets verified")
'''
        result = subprocess.run([str(python), "-c", script], cwd=ROOT, capture_output=True, text=True,
                                timeout=60, env=dict(os.environ, CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1"))
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("Effective summary/reflection stop sets verified", result.stdout)

    def test_empty_summary_retains_plus_prefix_and_only_none_is_no_summary(self):
        prefix = ("Here is the summary of my preferences based on previous conversations: "
                  " In the following conversation, keep this in mind to personalize your response.\n\nquestion")
        self.assertEqual(reward_messages("", "question", "answer"),
                         [{"role": "user", "content": prefix}, {"role": "assistant", "content": "answer"}])
        self.assertEqual(reward_messages(None, "question", "answer"),
                         [{"role": "user", "content": "question"}, {"role": "assistant", "content": "answer"}])

    def test_known_hub_models_resolve_pinned_snapshots_without_refs_main(self):
        revisions = json.loads((ROOT / "model-revisions.json").read_text())
        with patch("experiment.models.snapshot_download", return_value="/tmp/pinned-model") as download:
            for model, revision in revisions.items():
                local_model_path(model)
                download.assert_called_with(repo_id=model, revision=revision, local_files_only=True)


if __name__ == "__main__":
    unittest.main()
