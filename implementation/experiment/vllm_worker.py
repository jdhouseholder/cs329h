"""Isolated vLLM process: token IDs in/out over private JSONL pipes.

This module deliberately imports neither the training stack nor its tokenizer.
The parent renders and tokenizes prompts using the experiment's pinned tokenizer.
"""

import importlib.metadata
import json
import os
import sys
import traceback


def cuda_capacity_error(memory_fraction):
    """Check the visible worker device before a final training attempt starts."""
    import torch

    if not torch.cuda.is_available():
        return "CUDA is unavailable in the vLLM worker environment"
    if not torch.cuda.is_bf16_supported(including_emulation=False):
        return "The visible CUDA device does not support native BF16"
    free, total = torch.cuda.mem_get_info()
    required = total * memory_fraction  # Same startup threshold as the pinned vLLM GPU worker.
    if free < required:
        return (f"vLLM requires {required / 2**30:.2f} GiB free "
                f"({100 * memory_fraction:g}% of device memory), but only {free / 2**30:.2f} GiB is free")
    return None


def validate_stop_tokens(sampling_params, generation_config, *, summary_eos_token_ids, reflection_eos_token_ids,
                         model_eos_token_id=None):
    """Check the engine's effective EOS merging without starting an inference request."""
    for kind, token_ids in (("summary", summary_eos_token_ids), ("reflection", reflection_eos_token_ids)):
        parameters = sampling_params(stop_token_ids=token_ids, min_tokens=1 if kind == "summary" else 0)
        parameters.update_from_generation_config(generation_config, model_eos_token_id)
        if parameters.all_stop_token_ids != set(token_ids):
            raise ValueError(f"vLLM {kind} effective stop IDs differ: "
                             f"{sorted(parameters.all_stop_token_ids)} != {sorted(token_ids)}")


def serve(engine, sampling_params, requests, replies):
    for line in requests:
        request = json.loads(line)
        if request.get("shutdown"):
            return
        try:
            sampling = request.get("sampling")
            if sampling is None:
                sampling = [dict(temperature=0.0, top_p=1.0, top_k=-1)] * len(request["prompts"])
            if len(sampling) != len(request["prompts"]):
                raise ValueError("Expected one set of sampling parameters per prompt")
            outputs = engine.generate(
                [{"prompt_token_ids": ids} for ids in request["prompts"]],
                [sampling_params(
                    **parameters, repetition_penalty=request.get("repetition_penalty", 1.0),
                    **({"min_tokens": request["min_tokens"]} if "min_tokens" in request else {}),
                    max_tokens=request["max_new_tokens"],
                    stop_token_ids=request["eos_token_ids"], detokenize=False,
                ) for parameters in sampling],
                use_tqdm=False,
            )
            response = {"outputs": [
                {"token_ids": list(result.outputs[0].token_ids),
                 "finish_reason": result.outputs[0].finish_reason,
                 "stop_reason": result.outputs[0].stop_reason}
                for result in outputs
            ]}
        except Exception as error:
            traceback.print_exc(file=sys.stderr)
            response = {"error": f"{type(error).__name__}: {error}"}
        response["request_id"] = request.get("request_id")
        replies.write(json.dumps(response) + "\n")
        replies.flush()


def main():
    # Redirect even native/library stdout to the diagnostic log. Only this
    # duplicated pipe carries protocol replies; worker logs cannot corrupt it.
    with os.fdopen(os.dup(sys.stdout.fileno()), "w", buffering=1) as replies:
        os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
        request_id = None
        try:
            config = json.loads(sys.stdin.readline())
            request_id = config.get("request_id")
            from vllm import LLM, SamplingParams

            engine = LLM(
                model=config["model"], tokenizer=config["model"],
                dtype="bfloat16", seed=config["seed"],
                gpu_memory_utilization=config["memory_fraction"],
                max_model_len=config["max_model_len"],
                max_num_seqs=config.get("max_num_seqs", config["batch_size"]),
                max_num_batched_tokens=config.get("max_num_batched_tokens", 8192),
                enable_prefix_caching=True, enable_chunked_prefill=True,
                generation_config=config.get("generation_config", "vllm"), skip_tokenizer_init=True,
            )
            if "summary_eos_token_ids" in config:
                validate_stop_tokens(SamplingParams, engine.llm_engine.model_config.try_get_generation_config(),
                                     summary_eos_token_ids=config["summary_eos_token_ids"],
                                     reflection_eos_token_ids=config["reflection_eos_token_ids"])
            replies.write(json.dumps({"request_id": request_id, "ready": True, "versions": {
                name: importlib.metadata.version(name) for name in ("vllm", "torch", "transformers")
            }}) + "\n")
            replies.flush()
            serve(engine, SamplingParams, sys.stdin, replies)
        except Exception as error:
            traceback.print_exc(file=sys.stderr)
            replies.write(json.dumps({"request_id": request_id, "error": f"{type(error).__name__}: {error}"}) + "\n")
            replies.flush()
            raise SystemExit(1)


if __name__ == "__main__":
    main()
