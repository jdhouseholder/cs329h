"""Frozen vLLM generation without changing the reward-training environment."""

import atexit
import json
import os
from pathlib import Path
import selectors
import signal
import subprocess
import time

import torch
from transformers import AutoConfig, AutoTokenizer, GenerationConfig

from experiment.generations import capture_generation, generation_context, generation_details
from experiment.inference import plus_summary_decoding, reflection_sampling, summary_sampling
from experiment.models import FrozenLM, GenerationInputError, _chat_messages, _positive, local_model_path
from experiment.progress import event
from experiment.reflection import LEGACY_POLICY_PARSER
from experiment.summary import SummaryOutputError, log_summary_compliance

ROOT = Path(__file__).resolve().parents[1]


class Worker:
    def __init__(self, python, config, log_path, timeout=600):
        python = Path(python).expanduser()
        if not python.is_absolute():
            python = ROOT / python
        if not python.is_file():
            raise FileNotFoundError(f"Missing vLLM interpreter {python}; run scripts/setup-vllm.sh first.")
        self.timeout, self.log_path = timeout, Path(log_path)
        self._next_request_id = 0
        self._response_buffer = b""
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.log = self.log_path.open("a")
        env = dict(os.environ, HF_HUB_OFFLINE="1", VLLM_NO_USAGE_STATS="1",
                   VLLM_WORKER_MULTIPROC_METHOD="spawn",
                   XDG_CACHE_HOME=str(ROOT / ".cache"), VLLM_CACHE_ROOT=str(ROOT / ".cache/vllm"),
                   TRITON_CACHE_DIR=str(ROOT / ".cache/triton"),
                   TORCHINDUCTOR_CACHE_DIR=str(ROOT / ".cache/torchinductor"),
                   CUDA_CACHE_PATH=str(ROOT / ".cache/cuda"))
        try:
            self.process = subprocess.Popen(
                [str(python), "-u", "-m", "experiment.vllm_worker"], cwd=ROOT, env=env,
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.log,
                text=True, bufsize=1, start_new_session=True,
            )
            atexit.register(self.close)
            os.set_blocking(self.process.stdin.fileno(), False)
            response = self.request(config)
            if response.get("ready") is not True:
                raise RuntimeError("vLLM worker did not initialize")
            self.versions = response["versions"]
        except BaseException:
            self.close()
            raise

    def request(self, payload):
        if self.process is None:
            raise RuntimeError(f"vLLM worker is closed after failure or shutdown; see {self.log_path}")
        request_id = self._next_request_id
        self._next_request_id += 1
        try:
            pending = memoryview((json.dumps(dict(payload, request_id=request_id)) + "\n").encode())
            deadline = time.monotonic() + self.timeout
            with selectors.DefaultSelector() as selector:
                # A stopped worker may leave stdin open without consuming a
                # large prompt batch. Bound both directions by the same deadline.
                selector.register(self.process.stdin, selectors.EVENT_WRITE)
                while pending:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0 or not selector.select(remaining):
                        raise TimeoutError(f"vLLM exceeded {self.timeout}s while sending a request; see {self.log_path}")
                    sent = os.write(self.process.stdin.fileno(), pending)
                    pending = pending[sent:]
                selector.unregister(self.process.stdin)
                selector.register(self.process.stdout, selectors.EVENT_READ)
                # readline() can block forever after a readable but incomplete
                # JSON line. Read chunks under one deadline instead.
                while b"\n" not in self._response_buffer:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0 or not selector.select(remaining):
                        raise TimeoutError(f"vLLM exceeded {self.timeout}s; see {self.log_path}")
                    chunk = os.read(self.process.stdout.fileno(), 65536)
                    if not chunk:
                        raise RuntimeError(f"vLLM worker exited; see {self.log_path}")
                    self._response_buffer += chunk
            line, self._response_buffer = self._response_buffer.split(b"\n", 1)
            response = json.loads(line)
            if (not isinstance(response, dict) or type(response.get("request_id")) is not int
                    or response["request_id"] != request_id):
                raise RuntimeError(f"vLLM response request ID does not match {request_id}; see {self.log_path}")
            if "error" in response:
                raise RuntimeError(f"vLLM failed: {response['error']}; see {self.log_path}")
            return response
        except (OSError, ValueError, RuntimeError) as error:
            # A late response cannot be associated safely with a future request.
            # GEPA may retry reflection, so make failure terminal on this worker.
            self.close()
            raise RuntimeError(f"vLLM communication failed: {error}") from error

    def close(self):
        process = getattr(self, "process", None)
        self.process = None
        try:
            if process is not None:
                # The process group includes vLLM's engine subprocesses.
                try:
                    os.killpg(process.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    try:
                        os.killpg(process.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    process.wait(timeout=10)
        finally:
            if process is not None:
                for stream in (process.stdin, process.stdout):
                    try:
                        stream.close()
                    except OSError:
                        pass  # A broken stdin may fail while flushing on close.
            self.log.close()
            atexit.unregister(self.close)


class VLLMFrozenLM(FrozenLM):
    def __init__(self, model_name, device="cuda", max_input_tokens=15360,
                 summary_max_new_tokens=256, reflection_max_new_tokens=2048,
                 summary_protocol="fixed", summary_task_version="legacy",
                 *, batch_size=64, max_num_seqs=8, max_num_batched_tokens=16384,
                 memory_fraction=0.45, python=".venv-vllm/bin/python", seed=42, output=None,
                 plus_actor_postprocessing=True, summary_temperature=0.0, summary_top_p=1.0, summary_top_k=-1,
                 reflection_temperature=0.0, reflection_top_p=1.0, reflection_top_k=-1,
                 reflection_policy_parser=LEGACY_POLICY_PARSER, summary_extraction="completion"):
        if device != "cuda":
            raise ValueError("The vLLM backend requires --device cuda")
        if not 0 < memory_fraction < 1:
            raise ValueError("vLLM memory fraction must be between zero and one")
        self.device = torch.device("cuda")
        self.summary_protocol = summary_protocol
        self.summary_extraction = summary_extraction
        self.reflection_policy_parser = reflection_policy_parser
        self.plus_actor_postprocessing = plus_actor_postprocessing
        self.summary_task_version = summary_task_version
        self.summary_sampling = summary_sampling(dict(summary_temperature=summary_temperature,
                                                     summary_top_p=summary_top_p, summary_top_k=summary_top_k))
        self.reflection_sampling = reflection_sampling(dict(reflection_temperature=reflection_temperature,
                                                           reflection_top_p=reflection_top_p,
                                                           reflection_top_k=reflection_top_k))
        self.seed = seed
        self.reset_reflection(seed)
        self.max_input_tokens = _positive(max_input_tokens, "max_input_tokens")
        self.summary_max_new_tokens = _positive(summary_max_new_tokens, "summary_max_new_tokens")
        self.reflection_max_new_tokens = _positive(reflection_max_new_tokens, "reflection_max_new_tokens")
        self.summary_batch_size = _positive(batch_size, "batch_size")
        self.max_num_seqs = _positive(max_num_seqs, "max_num_seqs")
        self.max_num_batched_tokens = _positive(max_num_batched_tokens, "max_num_batched_tokens")
        if self.max_num_batched_tokens < self.max_num_seqs:
            raise ValueError("max_num_batched_tokens must be at least max_num_seqs")
        path = local_model_path(model_name)
        self.model_revision = path.name if path.parent.name == "snapshots" else None
        self.tokenizer = AutoTokenizer.from_pretrained(str(path), local_files_only=True)
        config = AutoConfig.from_pretrained(str(path), local_files_only=True)
        self.context_limit = config.max_position_embeddings
        if (path / "generation_config.json").exists():
            generation_config = GenerationConfig.from_pretrained(str(path), local_files_only=True)
        else:
            generation_config = GenerationConfig.from_model_config(config)
        eos = generation_config.eos_token_id
        if eos is None:
            eos = self.tokenizer.eos_token_id
        self.eos_token_ids = [] if eos is None else (list(eos) if isinstance(eos, (list, tuple)) else [eos])
        worker_options = {}
        if self.summary_protocol == "plus":
            self.summary_decoding = plus_summary_decoding(generation_config, self.tokenizer.eos_token_id)
            # vLLM unions the model generation_config EOS IDs into each request,
            # even with generation_config="vllm". Pin its engine-level EOS to the
            # tokenizer's ID; reflection adds the original extra IDs per request.
            config_directory = Path(output or ROOT / ".cache") / "vllm-generation-config"
            config_directory.mkdir(parents=True, exist_ok=True)
            (config_directory / "generation_config.json").write_text(
                json.dumps({"eos_token_id": self.tokenizer.eos_token_id}) + "\n")
            worker_options = {"generation_config": str(config_directory.resolve()),
                              "summary_eos_token_ids": [self.tokenizer.eos_token_id],
                              "reflection_eos_token_ids": self.eos_token_ids}
        event("model.load", "Starting isolated vLLM worker", model=str(path), batch_size=batch_size,
              max_num_seqs=max_num_seqs, max_num_batched_tokens=max_num_batched_tokens,
              memory_fraction=memory_fraction)
        self.worker = Worker(python, {
            "model": str(path), "seed": seed, "memory_fraction": memory_fraction, "batch_size": batch_size,
            "max_num_seqs": max_num_seqs, "max_num_batched_tokens": max_num_batched_tokens,
            "max_model_len": min(self.context_limit, max_input_tokens + max(
                summary_max_new_tokens, reflection_max_new_tokens)),
            **worker_options,
        }, Path(output or ROOT / ".cache") / "vllm-worker.log")
        self.backend_metadata = {"backend": "vllm", "versions": self.worker.versions,
                                 "dtype": "bfloat16", "prefix_caching": True,
                                 "summary_batch_size": batch_size, "memory_fraction": memory_fraction}
        self.backend_metadata.update(max_num_seqs=max_num_seqs, max_num_batched_tokens=max_num_batched_tokens)
        self.backend_metadata.update(summary_sampling=self.summary_sampling,
                                     reflection_sampling=self.reflection_sampling,
                                     seed=seed, summary_seed_policy="prompt-sha256-v1",
                                     reflection_seed_policy="search-seed-call-prompt-sha256-v1")
        if self.summary_protocol == "plus":
            self.backend_metadata["summary_decoding"] = self.summary_decoding
        event("model.load", "vLLM ready", **self.backend_metadata)

    def close(self):
        self.worker.close()

    def _decoding(self, *, reflection=False):
        if not reflection and getattr(self, "summary_protocol", "fixed") == "plus":
            return {"eos_token_ids": [self.summary_decoding["eos_token_id"]],
                    "repetition_penalty": self.summary_decoding["repetition_penalty"], "min_tokens": 1}
        return {"eos_token_ids": self.eos_token_ids, "repetition_penalty": 1.0, "min_tokens": 0}

    def _generate_many(self, conversations, max_new_tokens, *, reflection=False):
        if not conversations:
            return []
        texts = [self.tokenizer.apply_chat_template(_chat_messages(messages), tokenize=False,
                                                    add_generation_prompt=True) for messages in conversations]
        prompts = self.tokenizer(texts, add_special_tokens=False, truncation=False)["input_ids"]
        for ids in prompts:
            if len(ids) > self.max_input_tokens or len(ids) + max_new_tokens > self.context_limit:
                raise GenerationInputError(f"Generation input has {len(ids)} tokens plus {max_new_tokens} output tokens; "
                                 f"input budget is {self.max_input_tokens}, model context is {self.context_limit}. "
                                 "No text was truncated.")
        started = time.monotonic()
        event("generation.batch", "Starting vLLM generation", examples=len(prompts),
              input_tokens=sum(map(len, prompts)), max_new_tokens=max_new_tokens)
        decoding = self._decoding(reflection=reflection)
        response = self.worker.request({"prompts": prompts, "max_new_tokens": max_new_tokens,
                                        **decoding,
                                        "sampling": [self._sampling_parameters(ids, reflection=reflection)
                                                     for ids in prompts]})
        seconds = time.monotonic() - started
        outputs = response["outputs"]
        if len(outputs) != len(prompts):
            raise RuntimeError("vLLM returned the wrong number of generations")
        event("generation.batch", "vLLM generation complete", examples=len(prompts), seconds=round(seconds, 3),
              input_tokens=sum(map(len, prompts)), output_tokens=sum(len(o["token_ids"]) for o in outputs),
              summaries_per_second=round(len(prompts) / seconds, 3))
        return [(ids, result, seconds / len(prompts)) for ids, result in zip(prompts, outputs, strict=True)]

    def _finish(self, result, max_new_tokens, *, reflection=False):
        prompt, output, seconds = result
        ids = output["token_ids"]
        if output["finish_reason"] not in ("stop", "length"):
            raise RuntimeError(f"Unexpected vLLM finish reason: {output['finish_reason']}")
        decoding = self._decoding(reflection=reflection)
        eos = bool(ids and ids[-1] in decoding["eos_token_ids"])
        if output["finish_reason"] == "stop" and not eos:
            raise RuntimeError("vLLM stopped without a configured EOS token")
        raw = self._decode_generation(ids, max_new_tokens, eos, reflection, prompt_ids=prompt)
        generation_details(sampling=self._sampling_parameters(prompt, reflection=reflection))
        generation_details(decoding=decoding)
        return self._complete_generation(raw, input_tokens=len(prompt), generated_tokens=len(ids),
                                         max_new_tokens=max_new_tokens, eos_token_ids=decoding["eos_token_ids"],
                                         ended_with_eos=eos, seconds=seconds, reflection=reflection)

    def _generate(self, messages, max_new_tokens, *, reflection=False):
        return self._finish(self._generate_many([messages], max_new_tokens, reflection=reflection)[0], max_new_tokens,
                            reflection=reflection)

    def summarize_batch(self, histories, instruction, *, contexts):
        results = self._generate_many([self._summary_messages(h, instruction) for h in histories],
                                      self.summary_max_new_tokens)
        summaries = []
        for result, context in zip(results, contexts, strict=True):
            with generation_context(**context):
                try:
                    with capture_generation("summary", instruction=instruction,
                                            timing="amortized_batch", generation_backend="vllm") as record:
                        raw = self._finish(result, self.summary_max_new_tokens)
                        summary = self._normalize_summary(raw, record)
                        log_summary_compliance(raw, summary, ended_with_eos=record.get("ended_with_eos"),
                                               summary_task_version=getattr(self, "summary_task_version", "legacy"),
                                               output_capped=record.get("output_capped"))
                        record.update(valid=True, summary=summary, summary_words=len(summary.split()))
                        summaries.append(summary)
                except SummaryOutputError as error:
                    # Record every already-generated row, including failures;
                    # the adapter rejects the candidate before any RM training.
                    error.example_id = context.get("example_id")
                    summaries.append(error)
        return summaries
