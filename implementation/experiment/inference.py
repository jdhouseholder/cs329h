"""Saved generation settings shared by launchers and checkpoint evaluation."""

import hashlib
import json
import math


SUMMARY_SAMPLING_DEFAULTS = {
    "summary_temperature": 0.0,
    "summary_top_p": 1.0,
    "summary_top_k": -1,
}
REFLECTION_SAMPLING_DEFAULTS = {
    "reflection_temperature": 0.0,
    "reflection_top_p": 1.0,
    "reflection_top_k": -1,
}

DEFAULTS = {
    **SUMMARY_SAMPLING_DEFAULTS,
    **REFLECTION_SAMPLING_DEFAULTS,
    "generation_backend": "transformers",
    "summary_batch_size": 8,
    "vllm_max_num_seqs": None,
    "vllm_max_num_batched_tokens": 8192,
    "vllm_memory_fraction": 0.45,
    "vllm_python": ".venv-vllm/bin/python",
}

# Missing settings in saved runs retain their original engine limits. New CLI
# runs queue more requests than the GPU can run, allowing continuous batching.
NEW_RUN_DEFAULTS = dict(DEFAULTS, summary_batch_size=64, vllm_max_num_seqs=8,
                        vllm_max_num_batched_tokens=16384, reflection_temperature=1.0)


def settings(config):
    values = {key: config.get(key, default) for key, default in DEFAULTS.items()}
    # Only new CLI runs carry None. Missing fields in saved configurations keep
    # the original greedy decoding, including older plus-paper runs.
    if values["summary_temperature"] is None:
        values["summary_temperature"] = 1.0 if config.get("protocol") == "plus-paper" else 0.0
    for prefix in ("summary", "reflection"):
        for suffix in ("temperature", "top_p"):
            name = f"{prefix}_{suffix}"
            value = values[name]
            if type(value) not in (int, float) or not math.isfinite(value):
                raise ValueError(f"{name} must be finite")
        if values[f"{prefix}_temperature"] < 0:
            raise ValueError(f"{prefix}_temperature must be nonnegative (zero selects greedy decoding)")
        if not 0 < values[f"{prefix}_top_p"] <= 1:
            raise ValueError(f"{prefix}_top_p must be in (0, 1]")
        top_k = values[f"{prefix}_top_k"]
        if type(top_k) is not int or (top_k != -1 and top_k < 1):
            raise ValueError(f"{prefix}_top_k must be -1 (disabled) or a positive integer")
    if values["generation_backend"] not in ("transformers", "vllm"):
        raise ValueError("generation_backend must be transformers or vllm")
    if values["vllm_max_num_seqs"] is None:
        values["vllm_max_num_seqs"] = values["summary_batch_size"]
    for name in ("summary_batch_size", "vllm_max_num_seqs", "vllm_max_num_batched_tokens"):
        if type(values[name]) is not int or values[name] < 1:
            raise ValueError(f"{name} must be a positive integer")
    if values["vllm_max_num_batched_tokens"] < values["vllm_max_num_seqs"]:
        raise ValueError("vllm_max_num_batched_tokens must be at least vllm_max_num_seqs")
    if not 0 < values["vllm_memory_fraction"] < 1:
        raise ValueError("vllm_memory_fraction must be between zero and one")
    return values


def add_arguments(parser, *, inherit=False, include_backend=True):
    def default(key):
        return None if inherit else NEW_RUN_DEFAULTS[key]

    if include_backend:
        parser.add_argument("--generation-backend", choices=("transformers", "vllm"),
                            default=default("generation_backend"), help="Frozen summary/reflection engine.")
    parser.add_argument("--summary-temperature", type=float,
                        help="Summary sampling temperature (new plus-paper runs: 1.0; development: 0/greedy).")
    parser.add_argument("--summary-top-p", type=float, default=default("summary_top_p"),
                        help="Summary nucleus sampling probability (default: 1.0, no filtering).")
    parser.add_argument("--summary-top-k", type=int, default=default("summary_top_k"),
                        help="Summary top-k sampling (-1 disables filtering; default: -1).")
    parser.add_argument("--reflection-temperature", type=float, default=default("reflection_temperature"),
                        help="GEPA reflection sampling temperature (new runs: 1.0; zero selects greedy decoding).")
    parser.add_argument("--reflection-top-p", type=float, default=default("reflection_top_p"),
                        help="Reflection nucleus sampling probability (default: 1.0).")
    parser.add_argument("--reflection-top-k", type=int, default=default("reflection_top_k"),
                        help="Reflection top-k sampling (-1 disables filtering; default: -1).")
    parser.add_argument("--summary-batch-size", type=int, default=default("summary_batch_size"),
                        help="Uncached summaries queued per vLLM call (default: 64); unrelated to GPU/RM batch size.")
    parser.add_argument("--vllm-max-num-seqs", type=int, default=default("vllm_max_num_seqs"),
                        help="Maximum concurrently scheduled sequences (default: 8).")
    parser.add_argument("--vllm-max-num-batched-tokens", type=int, default=default("vllm_max_num_batched_tokens"),
                        help="Token budget per scheduler iteration (default: 16384).")
    parser.add_argument("--vllm-memory-fraction", type=float, default=default("vllm_memory_fraction"),
                        help="Fraction of total GPU memory reserved by vLLM (default: 0.45).")
    parser.add_argument("--vllm-python", default=default("vllm_python"),
                        help="Separate vLLM interpreter, relative to implementation/.")


def overrides(args):
    return {key: getattr(args, key) for key in DEFAULTS if getattr(args, key, None) is not None}


def summary_sampling(config):
    generation = settings(config)
    return {key.removeprefix("summary_"): generation[key] for key in SUMMARY_SAMPLING_DEFAULTS}


def reflection_sampling(config):
    generation = settings(config)
    return {key.removeprefix("reflection_"): generation[key] for key in REFLECTION_SAMPLING_DEFAULTS}


def sampling_identity(config):
    """Include the run seed whenever cached summaries contain sampled draws."""
    parameters = summary_sampling(config)
    sampled = parameters["temperature"] > 0
    return dict(parameters, seed=config.get("seed", 42) if sampled else None,
                seed_policy="prompt-sha256-v1" if sampled else None)


def prompt_seed(seed, token_ids):
    """One reproducible sampled draw per prompt, independent of cache misses/order."""
    payload = json.dumps([seed, token_ids], separators=(",", ":")).encode()
    return int.from_bytes(hashlib.sha256(payload).digest()[:4], "big")


def plus_summary_decoding(generation_config, tokenizer_eos_token_id):
    """PLUS overrides EOS/minimum length and inherits the model's repetition penalty."""
    penalty = getattr(generation_config, "repetition_penalty", 1.0)
    if type(penalty) not in (int, float) or not math.isfinite(penalty) or penalty <= 0:
        raise ValueError("The model generation_config repetition_penalty must be finite and positive")
    if type(tokenizer_eos_token_id) is not int or tokenizer_eos_token_id < 0:
        raise ValueError("PLUS summary decoding requires a tokenizer EOS token ID")
    return {"repetition_penalty": penalty, "min_new_tokens": 1, "eos_token_id": tokenizer_eos_token_id}
