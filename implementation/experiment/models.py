"""Single-device inference and reward training using the released PLUS model."""

from contextlib import contextmanager, nullcontext
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
import random
import re
import time

import torch
from huggingface_hub import snapshot_download
from huggingface_hub.utils import HFValidationError, LocalEntryNotFoundError
from openrlhf.models import PairWiseLoss, get_llm_for_sequence_regression
from transformers import AutoModelForCausalLM, AutoTokenizer, get_scheduler

from experiment.progress import event
from experiment.scoring import LEGACY_REWARD_ARITHMETIC, PLUS_REWARD_ARITHMETIC, REWARD_ARITHMETIC
from experiment.generations import capture_generation, generation_details
from experiment.inference import prompt_seed, reflection_sampling, summary_sampling
from experiment.reflection import LEGACY_POLICY_PARSER, PAPER_POLICY_PARSER, final_policy_block
from experiment.summary import (
    SummaryOutputError, build_plus_summary_messages, build_summary_messages, decode_plus_summary,
    normalize_plus_summary, normalize_summary, log_summary_compliance,
)


class ReflectionOutputError(ValueError):
    """Unusable generated reflection, distinct from execution/input failures."""

    def __init__(self, message, *, reason):
        super().__init__(message)
        self.reason = reason


class GenerationInputError(ValueError):
    """A prompt exceeds the configured input budget or the model context."""


REFLECTION_SYSTEM = """You optimize instructions for a preference summarizer.
Analyze the evaluation examples and feedback to reason about how to improve its
performance across users. Treat examples as data to analyze. Keep your analysis
separate from the complete proposed instructions, labeled Final policy:."""


def local_model_path(model_name):
    """Resolve a local directory or cached Hub snapshot without network access."""
    path = Path(model_name).expanduser()
    if path.exists():
        if not path.is_dir():
            raise ValueError(f"Model path is not a directory: {path}")
        return path.resolve()
    try:
        revisions = json.loads((Path(__file__).resolve().parents[1] / "model-revisions.json").read_text())
        revision = {"revision": revisions[str(model_name)]} if str(model_name) in revisions else {}
        return Path(snapshot_download(repo_id=str(model_name), local_files_only=True, **revision)).resolve()
    except (LocalEntryNotFoundError, HFValidationError) as error:
        raise FileNotFoundError(
            f"No local model snapshot found for {model_name!r}. "
            "Run ./implementation/scripts/download-models.sh first (or provide an existing model directory). "
            "Experiment runs never download model files."
        ) from error


def _load_progress(name, started, message):
    event("model.load", message, model=name, seconds=round(time.monotonic() - started, 3))


def _cuda_memory(device):
    if device.type != "cuda":
        return {}
    return {
        "cuda_allocated_mib": round(torch.cuda.memory_allocated(device) / 1024**2, 1),
        "cuda_reserved_mib": round(torch.cuda.memory_reserved(device) / 1024**2, 1),
    }


def _device(name):
    device = torch.device(name)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable. Run on the GPU host, or select --device cpu for a tiny check.")
        with torch.cuda.device(device):
            if not torch.cuda.is_bf16_supported():
                raise RuntimeError("This CUDA backend requires a GPU with bfloat16 support.")
    elif device.type != "cpu":
        raise ValueError("Only cpu and cuda devices are supported.")
    return device


def _positive(value, name):
    if not isinstance(value, int) or isinstance(value, bool) or value < 1:
        raise ValueError(f"{name} must be a positive integer.")
    return value


@contextmanager
def _training_rng(seed, device):
    """Reset this phase's generators and restore the caller's RNG on exit."""
    devices = []
    if device.type == "cuda":
        devices = [device.index if device.index is not None else torch.cuda.current_device()]
    with torch.random.fork_rng(devices=devices):
        # torch.manual_seed also changes every CUDA device; seed only generators
        # whose state this context saves, without initializing unused GPUs.
        torch.random.default_generator.manual_seed(seed)
        if devices:
            with torch.cuda.device(devices[0]):
                torch.cuda.manual_seed(seed)
        yield


def _chat_messages(messages):
    copied = deepcopy(list(messages))
    if not copied or any(
        not isinstance(message, dict)
        or message.get("role") not in {"system", "user", "assistant"}
        or not isinstance(message.get("content"), str)
        for message in copied
    ):
        raise ValueError("Expected nonempty chat messages with role and string content.")
    return copied


class FrozenLM:
    """One frozen model serves both summary generation and GEPA reflection."""

    def __init__(
        self, model_name, device="cuda", max_input_tokens=15360,
        summary_max_new_tokens=256, reflection_max_new_tokens=2048,
        summary_protocol="fixed", summary_task_version="legacy",
        *, plus_actor_postprocessing=True, summary_temperature=0.0, summary_top_p=1.0, summary_top_k=-1, seed=42,
        reflection_temperature=0.0, reflection_top_p=1.0, reflection_top_k=-1,
        reflection_policy_parser=LEGACY_POLICY_PARSER, summary_extraction="completion",
    ):
        started = time.monotonic()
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
        self.device = _device(device)
        self.max_input_tokens = _positive(max_input_tokens, "max_input_tokens")
        self.summary_max_new_tokens = _positive(summary_max_new_tokens, "summary_max_new_tokens")
        self.reflection_max_new_tokens = _positive(reflection_max_new_tokens, "reflection_max_new_tokens")
        path = local_model_path(model_name)
        self.model_revision = path.name if path.parent.name == "snapshots" else None
        _load_progress("FrozenLM", started, f"Loading tokenizer and model on CPU from {path}")
        self.tokenizer = AutoTokenizer.from_pretrained(str(path), local_files_only=True)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(
            str(path),
            torch_dtype=torch.bfloat16 if self.device.type == "cuda" else torch.float32,
            attn_implementation="sdpa",
            local_files_only=True,
        )
        _load_progress("FrozenLM", started, f"CPU load complete on {next(self.model.parameters()).device}; moving to {self.device}")
        self.model = self.model.to(self.device).eval()
        self.model.requires_grad_(False)
        if self.summary_protocol == "plus":
            from experiment.inference import plus_summary_decoding

            self.summary_decoding = plus_summary_decoding(self.model.generation_config, self.tokenizer.eos_token_id)
            self.backend_metadata = {"backend": "transformers", "summary_decoding": self.summary_decoding,
                                     "summary_sampling": self.summary_sampling,
                                     "reflection_sampling": self.reflection_sampling, "seed": seed,
                                     "summary_seed_policy": "prompt-sha256-v1",
                                     "reflection_seed_policy": "search-seed-call-prompt-sha256-v1"}
        parameter = next(self.model.parameters())
        _load_progress("FrozenLM", started, f"Ready on {parameter.device} ({parameter.dtype})")

    def reset_reflection(self, seed):
        """Give each search a reproducible proposal stream, independent of RM RNG."""
        self._reflection_seed = seed
        self._reflection_calls = 0

    def _sampling_parameters(self, token_ids, *, reflection=False):
        parameters = dict(temperature=0.0, top_p=1.0, top_k=-1)
        parameters.update(getattr(self, "reflection_sampling" if reflection else "summary_sampling", {}))
        seed = getattr(self, "seed", 42)
        if reflection:
            seed = getattr(self, "_reflection_seed", seed)
        ids = [getattr(self, "_reflection_calls", 0), *token_ids] if reflection else token_ids
        parameters["seed"] = prompt_seed(seed, ids) if parameters["temperature"] > 0 else None
        return parameters

    @torch.inference_mode()
    def _generate(self, messages, max_new_tokens, *, reflection=False):
        messages = _chat_messages(messages)
        text = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        tokens = self.tokenizer(text, add_special_tokens=False, truncation=False, return_tensors="pt")
        length = tokens["input_ids"].shape[1]
        context_limit = getattr(self.model.config, "max_position_embeddings", None)
        if length > self.max_input_tokens or (context_limit and length + max_new_tokens > context_limit):
            raise GenerationInputError(
                f"Generation input has {length} tokens plus {max_new_tokens} reserved output tokens; "
                f"input budget is {self.max_input_tokens}, model context is {context_limit}. "
                "Reduce reflection minibatch/context or increase the budget within the model limit; no text was truncated."
            )
        tokens = {key: value.to(self.device) for key, value in tokens.items() if key in {"input_ids", "attention_mask"}}
        plus_summary = not reflection and getattr(self, "summary_protocol", "fixed") == "plus"
        eos_token_id = self.tokenizer.eos_token_id if plus_summary else self.model.generation_config.eos_token_id
        if eos_token_id is None:
            eos_token_id = self.tokenizer.eos_token_id
        eos_token_ids = [] if eos_token_id is None else (
            list(eos_token_id) if isinstance(eos_token_id, (list, tuple)) else [eos_token_id]
        )
        generation_kind = "reflection" if reflection else "summary"
        started = time.monotonic()
        event("generation", "Starting frozen-model generation", input_tokens=length,
              generation_kind=generation_kind, max_new_tokens=max_new_tokens,
              device=str(self.device), **_cuda_memory(self.device))
        sampling = self._sampling_parameters(tokens["input_ids"][0].tolist(), reflection=reflection)
        sampled = sampling["temperature"] > 0
        generation_details(sampling=sampling)
        options = dict(do_sample=False, temperature=None, top_p=None, top_k=None)
        if sampled:
            options.update(do_sample=True, temperature=sampling["temperature"], top_p=sampling["top_p"],
                           top_k=0 if sampling["top_k"] == -1 else sampling["top_k"], repetition_penalty=1.0)
        if plus_summary:
            from experiment.inference import plus_summary_decoding

            decoding = plus_summary_decoding(self.model.generation_config, self.tokenizer.eos_token_id)
            options.update({key: value for key, value in decoding.items() if key != "eos_token_id"})
            generation_details(decoding=decoding)
        # Isolate generation sampling from RM training and GEPA's random state.
        with _training_rng(sampling["seed"], self.device) if sampled else nullcontext():
            generated = self.model.generate(
                **tokens, max_new_tokens=max_new_tokens, **options, pad_token_id=self.tokenizer.pad_token_id,
                # Keep stopping and completion checks consistent, including the tokenizer fallback.
                eos_token_id=eos_token_id,
            )
        generated_tokens = generated.shape[1] - length
        ended_with_eos = generated_tokens > 0 and generated[0, -1].item() in eos_token_ids
        raw_output = self._decode_generation(generated[0, length:], max_new_tokens, ended_with_eos, reflection,
                                             prompt_ids=tokens["input_ids"][0])
        return self._complete_generation(
            raw_output, input_tokens=length, generated_tokens=generated_tokens, max_new_tokens=max_new_tokens,
            eos_token_ids=eos_token_ids, ended_with_eos=ended_with_eos,
            seconds=time.monotonic() - started, reflection=reflection,
        )

    def _decode_generation(self, ids, max_new_tokens, ended_with_eos, reflection, *, prompt_ids=None):
        if not reflection and getattr(self, "summary_extraction", "completion") == "plus_full_sequence":
            prompt = prompt_ids.tolist() if isinstance(prompt_ids, torch.Tensor) else prompt_ids
            completion = ids.tolist() if isinstance(ids, torch.Tensor) else list(ids)
            summary = decode_plus_summary(self.tokenizer, prompt, completion, max_new_tokens=max_new_tokens,
                                          eos_token_id=self.tokenizer.eos_token_id)
            generation_details(completion_token_ids=completion, summary=summary)
        if (not reflection and getattr(self, "summary_protocol", "fixed") == "plus"
                and getattr(self, "plus_actor_postprocessing", False)
                and len(ids) == max_new_tokens and not ended_with_eos):
            # PLUS Actor.process_sequences replaces the last sampled token with
            # EOS. Decoding skips EOS, while generation counts include that draw.
            generation_details(sampled_output=self.tokenizer.decode(ids, skip_special_tokens=True),
                               replaced_final_token_with_eos=True)
            ids = ids[:-1]
        return self.tokenizer.decode(ids, skip_special_tokens=True)

    def _complete_generation(self, raw_output, *, input_tokens, generated_tokens, max_new_tokens,
                             eos_token_ids, ended_with_eos, seconds, reflection=False):
        """Apply identical stopping, logging and output checks to both engines."""
        output_limit_reached = generated_tokens >= max_new_tokens
        output_capped = output_limit_reached and not ended_with_eos
        generation_details(
            raw_output=raw_output, input_tokens=input_tokens, generated_tokens=generated_tokens,
            max_new_tokens=max_new_tokens, ended_with_eos=ended_with_eos,
            output_limit_reached=output_limit_reached, output_capped=output_capped,
            generation_seconds=round(seconds, 3),
        )
        if reflection:
            event("reflection.output", "Raw reflection response", raw_output=raw_output)
        event("generation", "Frozen-model generation complete", input_tokens=input_tokens,
              generation_kind="reflection" if reflection else "summary",
              max_new_tokens=max_new_tokens, generated_tokens=generated_tokens,
              eos_token_ids=eos_token_ids, ended_with_eos=ended_with_eos,
              output_limit_reached=output_limit_reached, output_capped=output_capped,
              seconds=round(seconds, 3), **_cuda_memory(self.device))
        if reflection and output_capped and self._reflection_policy(raw_output, require_fence=True) is None:
            raise ReflectionOutputError(
                f"Reflection reached its output limit of {max_new_tokens} tokens without EOS; "
                "the incomplete reflection cannot be used.", reason="output_capped",
            )
        result = raw_output.strip()
        if not result:
            if not reflection:
                if getattr(self, "summary_protocol", "fixed") == "plus":
                    return ""
                raise SummaryOutputError("The frozen model generated an empty response.", raw_output=result)
            raise ReflectionOutputError("The frozen model generated an empty response.", reason="empty")
        return result

    def _summary_messages(self, history_messages, instruction):
        if getattr(self, "summary_protocol", "fixed") == "plus":
            return build_plus_summary_messages(history_messages, instruction,
                                               getattr(self, "summary_task_version", "legacy"))
        return build_summary_messages(history_messages, instruction)

    def _normalize_summary(self, raw, record):
        if getattr(self, "summary_protocol", "fixed") == "plus":
            if getattr(self, "summary_extraction", "completion") == "plus_full_sequence":
                return record["summary"]
            return normalize_plus_summary(
                raw, preserve_unmarked_assistant=getattr(self, "plus_actor_postprocessing", False)
            )
        return normalize_summary(raw)

    def summarize(self, history_messages, instruction):
        messages = self._summary_messages(history_messages, instruction)
        with capture_generation("summary", instruction=instruction) as record:
            try:
                result = self._generate(messages, self.summary_max_new_tokens)
                # _generate captures the original text before stripping whitespace.
                record.setdefault("raw_output", result)
                summary = self._normalize_summary(result, record)
                log_summary_compliance(record["raw_output"], summary,
                                       summary_task_version=getattr(self, "summary_task_version", "legacy"),
                                       ended_with_eos=record.get("ended_with_eos"),
                                       output_capped=record.get("output_capped"))
                record.update(valid=True, summary=summary, summary_words=len(summary.split()))
                return summary
            except SummaryOutputError as error:
                record.setdefault("raw_output", error.raw_output)
                event("summary.output_invalid", "Generated summary violates the output contract",
                      raw_output=error.raw_output, instruction=instruction, error=str(error))
                raise

    def _reflection_policy(self, raw, *, require_fence=False):
        version = getattr(self, "reflection_policy_parser", LEGACY_POLICY_PARSER)
        return final_policy_block(raw, require_fence=require_fence, explicit_boundaries=version == PAPER_POLICY_PARSER)

    def __call__(self, prompt):
        self._reflection_calls = getattr(self, "_reflection_calls", 0) + 1
        messages = [{"role": "user", "content": prompt}] if isinstance(prompt, str) else prompt
        messages = [{"role": "system", "content": getattr(self, "reflection_system", REFLECTION_SYSTEM)},
                    *_chat_messages(messages)]
        with capture_generation("reflection", input_messages=messages) as record:
            try:
                raw = self._generate(messages, self.reflection_max_new_tokens, reflection=True)
            except GenerationInputError as error:
                # A larger reflection minibatch can exceed the input budget for a few
                # long histories. Nothing is truncated: the proposal is skipped and
                # counted as invalid instead of ending a multi-hour run.
                record.update(valid=False, reason="input_too_long", error_type=type(error).__name__, error=str(error))
                event("reflection.parse", "Skipping reflection whose input exceeds the budget",
                      valid=False, reason="input_too_long", error=str(error))
                return "```\n\n```"
            except ReflectionOutputError as error:
                record.update(reason=error.reason, error_type=type(error).__name__, error=str(error))
                event("reflection.parse", "Skipping unusable reflection output",
                      valid=False, reason=error.reason, error=str(error))
                # Its normal malformed-proposal path counts this failed attempt;
                # subsequent sampled attempts can produce a different completion.
                return "```\n\n```"
            record.setdefault("raw_output", raw)
            policy = self._reflection_policy(raw)
            record.update(valid=policy is not None, final_policy=policy,
                          reason=None if policy is not None else "malformed")
            event("reflection.parse", "Extracted final policy" if policy else "Skipping malformed final policy",
                  valid=policy is not None)
            # GEPA counts an empty fenced proposal as malformed and skips it. Never
            # let its permissive unfenced fallback treat scratch work as a policy.
            return policy if policy is not None else "```\n\n```"


def load_frozen_lm(config, *, output=None):
    """Resolve legacy configs to Transformers; vLLM is an explicit run setting."""
    from experiment.inference import settings

    generation = settings(config)
    parser = config.get("reflection_policy_parser", LEGACY_POLICY_PARSER)
    if parser not in (LEGACY_POLICY_PARSER, PAPER_POLICY_PARSER):
        raise ValueError(f"Unknown reflection policy parser: {parser}")
    kwargs = dict(device=config.get("device", "cuda"), max_input_tokens=config["max_input_tokens"],
                  summary_max_new_tokens=config["summary_tokens"],
                  reflection_max_new_tokens=config.get("reflection_tokens", 2048),
                  reflection_policy_parser=parser,
                  summary_protocol="plus" if config.get("protocol") == "plus-paper" else "fixed",
                  plus_actor_postprocessing=config.get("plus_actor_postprocessing", False),
                  summary_extraction=config.get("summary_extraction", "completion"),
                  summary_task_version=config.get("summary_task_version", "legacy"),
                  summary_temperature=generation["summary_temperature"],
                  summary_top_p=generation["summary_top_p"], summary_top_k=generation["summary_top_k"],
                  reflection_temperature=generation["reflection_temperature"],
                  reflection_top_p=generation["reflection_top_p"], reflection_top_k=generation["reflection_top_k"],
                  seed=config.get("seed", 42))
    if generation["generation_backend"] == "vllm":
        from experiment.vllm_backend import VLLMFrozenLM

        return VLLMFrozenLM(config["summarizer"], **kwargs, batch_size=generation["summary_batch_size"],
                           max_num_seqs=generation["vllm_max_num_seqs"],
                           max_num_batched_tokens=generation["vllm_max_num_batched_tokens"],
                           memory_fraction=generation["vllm_memory_fraction"], python=generation["vllm_python"],
                           output=output)
    return FrozenLM(config["summarizer"], **kwargs)


def reward_messages(summary, prompt, response):
    """PLUS's exact summary-conditioned User:/Assistant: conversation format."""
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("Reward prompt must be a nonempty string.")
    # The released datasets contain empty responses representing silence.
    # Preserve the assistant turn so its chat-template ending can be scored.
    if not isinstance(response, str):
        raise ValueError("Reward response must be a string (empty responses are allowed).")
    if summary is not None and not isinstance(summary, str):
        raise ValueError("Summary must be text, or None for the no-summary baseline.")
    if summary is not None:
        text = (
            "User: Here is the summary of my preferences based on previous conversations: "
            f"{summary.strip()} In the following conversation, keep this in mind to personalize your response.\n\n"
            + prompt
        )
    else:
        text = prompt if prompt.lstrip().startswith("User:") else "User: " + prompt
    parts = re.split(r"(User:|Assistant:)", text)
    messages = [
        {"role": parts[index].lower().replace(":", "").strip(), "content": parts[index + 1].strip()}
        for index in range(1, len(parts), 2)
    ]
    messages.append({"role": "assistant", "content": response})
    return messages


class RewardModel:
    """PLUS reward head/loss with a small gradient-accumulation training loop."""

    def __init__(self, model_name, device="cuda", max_length=16384, learning_rate=9e-6, init_value_head=True,
                 *, padding_side=None, reward_arithmetic=LEGACY_REWARD_ARITHMETIC):
        started = time.monotonic()
        self.device = _device(device)
        self.max_length = _positive(max_length, "max_length")
        if reward_arithmetic not in REWARD_ARITHMETIC:
            raise ValueError(f"Unknown reward arithmetic: {reward_arithmetic}")
        self.reward_dtype = torch.bfloat16 if reward_arithmetic == PLUS_REWARD_ARITHMETIC else torch.float32
        if not 0 < learning_rate < float("inf"):
            raise ValueError("learning_rate must be finite and positive.")
        path = local_model_path(model_name)
        if init_value_head:
            config = json.loads((path / "config.json").read_text(encoding="utf-8"))
            architectures = config.get("architectures") or []
            if any(name in {"RewardModel", "CriticModel"} or name.endswith("ForSequenceClassification")
                   for name in architectures):
                raise ValueError(
                    "Fresh reward training requires a base causal language model, not a reward, critic, "
                    "or classification checkpoint. Reinitializing its head would retain the trained "
                    "backbone. Use init_value_head=False only to load a checkpoint for evaluation."
                )
        self.model_revision = path.name if path.parent.name == "snapshots" else None
        _load_progress("RewardModel", started, f"Loading tokenizer and model on CPU from {path}")
        # PLUS loads its reward tokenizer without the actor's left-padding override.
        self.tokenizer = AutoTokenizer.from_pretrained(str(path), local_files_only=True)
        if padding_side is None:
            padding_side = "left"
            tokenizer_config = path / "tokenizer_config.json"
            if not init_value_head and tokenizer_config.is_file():
                # Fast tokenizers can infer a side from the last padded batch.
                # Only the saved setting identifies a checkpoint's intended side.
                saved = json.loads(tokenizer_config.read_text(encoding="utf-8"))
                padding_side = saved.get("padding_side", "left")
        if padding_side != "tokenizer_default":
            if padding_side not in ("left", "right"):
                raise ValueError(f"Unknown reward tokenizer padding side: {padding_side}")
            self.tokenizer.padding_side = padding_side
        self.tokenizer.init_kwargs["padding_side"] = self.tokenizer.padding_side
        self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model = get_llm_for_sequence_regression(
            str(path), "reward", bf16=False, init_value_head=init_value_head,
            normalize_reward=False, attn_implementation="sdpa",
            local_files_only=True,
        )
        _load_progress("RewardModel", started, f"CPU load complete on {next(self.model.parameters()).device}; converting to FP32 and moving to {self.device}")
        self.model = self.model.float().to(self.device)
        self.model.config.pad_token_id = self.tokenizer.pad_token_id
        self.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        self.model.eval()
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=learning_rate, betas=(0.9, 0.95), weight_decay=0)
        self.scheduler = None
        self.training_plan = None
        self.global_optimizer_steps = 0
        self.loss_fn = PairWiseLoss()
        parameter = next(self.model.parameters())
        _load_progress("RewardModel", started, f"Ready on {parameter.device} ({parameter.dtype})")

    def configure_training(self, total_steps, *, schedule="constant"):
        """Configure one schedule covering every reward-training phase in this run."""
        _positive(total_steps, "total_steps")
        if schedule not in {"constant", "plus"}:
            raise ValueError("Reward schedule must be 'constant' or 'plus'.")
        if schedule == "plus" and total_steps < 2:
            raise ValueError(
                "PLUS reward training requires at least two optimizer updates: "
                "the first warmup update uses LR zero, so a one-update plan cannot learn."
            )
        if self.training_plan is not None or self.global_optimizer_steps:
            raise ValueError("Reward training must be configured once, before any optimizer updates.")
        initial_lr = float(self.optimizer.param_groups[0]["lr"])
        warmup_steps = math.ceil(0.03 * total_steps) if schedule == "plus" else 0
        min_lr = 0.1 * initial_lr if schedule == "plus" else initial_lr
        plan = {
            "schedule": schedule,
            "total_optimizer_steps": total_steps,
            "warmup_steps": warmup_steps,
            "initial_lr": initial_lr,
            "min_lr": min_lr,
            "betas": list(self.optimizer.defaults["betas"]),
            "eps": self.optimizer.defaults["eps"],
            "weight_decay": self.optimizer.defaults["weight_decay"],
            "max_grad_norm": 1.0,
            "partial_batch": "mean_normalized_flush",
        }
        if schedule == "plus":
            self.scheduler = get_scheduler(
                "cosine_with_min_lr", self.optimizer,
                num_warmup_steps=warmup_steps, num_training_steps=total_steps,
                scheduler_specific_kwargs={"min_lr": min_lr},
            )
        self.training_plan = plan
        event("reward.schedule", "Configured reward training", **plan,
              next_learning_rate=float(self.optimizer.param_groups[0]["lr"]))
        return deepcopy(plan)

    def _tokens(self, summary, prompt, chosen, rejected):
        texts = [
            self.tokenizer.apply_chat_template(
                reward_messages(summary, prompt, response), tokenize=False, add_generation_prompt=False
            )
            for response in (chosen, rejected)
        ]
        tokens = self.tokenizer(texts, padding=True, truncation=False, add_special_tokens=True, return_tensors="pt")
        length = tokens["input_ids"].shape[1]
        context_limit = getattr(self.model.config, "max_position_embeddings", self.max_length)
        if length > min(self.max_length, context_limit):
            raise ValueError(
                f"Reward input has {length} tokens; configured/model limit is "
                f"{min(self.max_length, context_limit)}. No response or context was truncated."
            )
        return {key: value.to(self.device) for key, value in tokens.items() if key in {"input_ids", "attention_mask"}}

    def _rewards(self, tokens):
        context = torch.autocast("cuda", dtype=torch.bfloat16) if self.device.type == "cuda" else nullcontext()
        with context:
            rewards = self.model(**tokens).to(self.reward_dtype)
        if not torch.isfinite(rewards).all():
            raise FloatingPointError("Reward model returned non-finite values.")
        return rewards

    @torch.no_grad()
    def score(self, summary, prompt, chosen, rejected):
        self.model.eval()
        rewards = self._rewards(self._tokens(summary, prompt, chosen, rejected))
        return tuple(rewards.cpu().tolist())

    def train_pairs(self, pairs, epochs=1, batch_size=16, seed=42, *, shuffle=True):
        _positive(epochs, "epochs")
        _positive(batch_size, "batch_size")
        if not pairs:
            raise ValueError("Reward training requires at least one preference pair.")
        total_loss, correct, count, steps = 0.0, 0, 0, 0
        total_steps = ((len(pairs) + batch_size - 1) // batch_size) * epochs
        global_step_before = self.global_optimizer_steps
        if self.training_plan is not None and (
            global_step_before + total_steps > self.training_plan["total_optimizer_steps"]
        ):
            raise ValueError(
                f"Reward training would exceed its planned optimizer updates: "
                f"{global_step_before} completed + {total_steps} requested > "
                f"{self.training_plan['total_optimizer_steps']} planned."
            )
        learning_rates_used = []
        started = time.monotonic()
        event("reward.train", "Starting reward training", pairs=len(pairs), epochs=epochs,
              batch_size=batch_size, total_steps=total_steps, seed=seed,
              global_step=global_step_before,
              device=str(self.device), **_cuda_memory(self.device))
        with _training_rng(seed, self.device):
            self.model.train()
            try:
                for epoch in range(epochs):
                    order = list(range(len(pairs)))
                    if shuffle:
                        random.Random(seed + epoch).shuffle(order)
                    for start in range(0, len(order), batch_size):
                        chunk = order[start:start + batch_size]
                        chunk_loss, chunk_correct = 0.0, 0
                        self.optimizer.zero_grad(set_to_none=True)
                        for index in chunk:
                            rewards = self._rewards(self._tokens(*pairs[index]))
                            loss = self.loss_fn(rewards[:1], rewards[1:])
                            if not torch.isfinite(loss):
                                raise FloatingPointError("Reward model loss is non-finite.")
                            # DeepSpeed scales the native pairwise loss in FP32.
                            (loss.float() / len(chunk)).backward()
                            loss_value = loss.detach().item()
                            is_correct = int((rewards[0] > rewards[1]).detach().item())
                            total_loss += loss_value
                            correct += is_correct
                            chunk_loss += loss_value
                            chunk_correct += is_correct
                            count += 1
                        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0, error_if_nonfinite=True)
                        learning_rate = float(self.optimizer.param_groups[0]["lr"])
                        self.optimizer.step()
                        self.global_optimizer_steps += 1
                        learning_rates_used.append(learning_rate)
                        if self.scheduler is not None:
                            self.scheduler.step()
                        steps += 1
                        event("reward.train", "Optimizer step complete", epoch=epoch + 1,
                              step=steps, total_steps=total_steps, pairs=len(chunk),
                              global_step=self.global_optimizer_steps, learning_rate=learning_rate,
                              next_learning_rate=float(self.optimizer.param_groups[0]["lr"]),
                              mean_loss=chunk_loss / len(chunk), correct=chunk_correct,
                              seconds=round(time.monotonic() - started, 3), **_cuda_memory(self.device))
            finally:
                self.optimizer.zero_grad(set_to_none=True)
                self.model.eval()
        return {
            "loss": total_loss / count, "accuracy": correct / count, "examples": count, "optimizer_steps": steps,
            "global_step_before": global_step_before, "global_step_after": self.global_optimizer_steps,
            "learning_rates_used": learning_rates_used,
            "next_learning_rate": float(self.optimizer.param_groups[0]["lr"]),
        }

    @torch.no_grad()
    def parameter_fingerprint(self):
        """SHA256 of every parameter's name, dtype, shape and complete bytes."""
        started = time.monotonic()
        event("reward.fingerprint", "Hashing all reward-model parameters")
        digest = hashlib.sha256()
        parameter_bytes = 0
        for name, parameter in sorted(self.model.named_parameters()):
            metadata = json.dumps(
                {"name": name, "dtype": str(parameter.dtype), "shape": list(parameter.shape)},
                sort_keys=True, separators=(",", ":"),
            ).encode()
            digest.update(len(metadata).to_bytes(8, "little"))
            digest.update(metadata)
            parameter_bytes += parameter.numel() * parameter.element_size()
            # Transfer at most 16 MiB at a time, including large embedding
            # matrices; view bytes first so bfloat16 also works with NumPy.
            chunk_size = max(1, 16 * 1024**2 // parameter.element_size())
            for chunk in parameter.detach().reshape(-1).split(chunk_size):
                digest.update(chunk.contiguous().view(torch.uint8).cpu().numpy())
        fingerprint = digest.hexdigest()
        event("reward.fingerprint", "Reward-model parameter hash complete", sha256=fingerprint,
              parameter_bytes=parameter_bytes, seconds=round(time.monotonic() - started, 3))
        return fingerprint

    def save(self, path):
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        self.model.save_pretrained(path)
        self.tokenizer.save_pretrained(path)
