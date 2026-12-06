"""Experimental protocols with selection restricted to training data."""

from pathlib import Path
from experiment.reflection import LEGACY_POLICY_PARSER, PAPER_POLICY_PARSER
from experiment.scoring import (
    DEFAULT_SEARCH_OBJECTIVE, LEGACY_REWARD_ARITHMETIC, PLUS_REWARD_ARITHMETIC, SEARCH_OBJECTIVES,
)
from experiment.summary import SUMMARY_TASK_VERSIONS


DEVELOPMENT_DEFAULTS = {
    "train_limit": 1024, "validation_limit": 256, "validation_fraction": 0.1,
    "rounds": 2, "epochs": 1, "batch_size": 128, "max_metric_calls": 2048,
    "max_input_tokens": 15360, "max_reward_tokens": 16384,
    "learning_rate": 9e-6, "summary_tokens": 256,
    "rollout_batch_size": 0, "max_proposals": 0,
    "search_objective": DEFAULT_SEARCH_OBJECTIVE,
}
PAPER_DEFAULTS = {
    **DEVELOPMENT_DEFAULTS,
    "train_limit": 0, "validation_limit": 0, "validation_fraction": 0.0,
    "batch_size": 256, "rollout_batch_size": 256,
    # Computed by paper_search_budget from the selection rows: the incumbent
    # plus seven challengers and their screens. GEPA spends it on screens and
    # full evaluations; rejected proposals do not impose a separate early stop.
    "max_metric_calls": None, "max_proposals": 0, "reflection_minibatch_size": 3,
}
# Candidate selection uses training rollouts for the paper protocol and a
# training holdout for development.
SELECTION_SOURCES = {"development": ("validation",), "plus-paper": ("rollout",)}
PAPER_EVALUATION_SOURCE = "evaluation_split"
# Readers also accept the source tag recorded in earlier runs.
PAPER_EVALUATION_SOURCES = (PAPER_EVALUATION_SOURCE, "official_test")


def saved_selection_source(config):
    """Validate saved selection metadata without inventing missing provenance."""
    protocol = config.get("protocol", "development")
    if protocol not in SELECTION_SOURCES:
        raise ValueError("Unknown experiment protocol")
    value = config.get("selection_source", "validation" if protocol == "development" else None)
    if value not in SELECTION_SOURCES[protocol]:
        raise ValueError(f"{protocol} requires selection_source={SELECTION_SOURCES[protocol][0]}")
    return value


def validate_execution_protocol(config):
    """Require the supported selection and reporting settings."""
    saved_selection_source(config)
    if config.get("protocol") != "plus-paper":
        return
    if config.get("evaluation_pair", "reward") != "eval":
        raise ValueError("Current plus-paper runs require evaluation_pair=eval for final scoring.")


def paper_search_budget(selection_rows, reflection_minibatch_size):
    """Incumbent plus seven fully evaluated challengers, each after a passed screen."""
    return 8 * selection_rows + 7 * 2 * reflection_minibatch_size


def resolve_protocol(args, root):
    args.protocol = getattr(args, "protocol", "development")
    if args.protocol not in {"development", "plus-paper"}:
        raise ValueError("Unknown experiment protocol")
    paper = args.protocol == "plus-paper"
    args.summary_cache = False
    args.summary_memoization = False
    args.summary_extraction = "plus_full_sequence" if paper else "completion"
    args.reward_arithmetic = PLUS_REWARD_ARITHMETIC if paper else LEGACY_REWARD_ARITHMETIC
    args.selection_source = getattr(args, "selection_source", None) or ("rollout" if paper else "validation")
    if args.selection_source not in SELECTION_SOURCES[args.protocol]:
        raise ValueError(f"{args.protocol} supports selection on: {', '.join(SELECTION_SOURCES[args.protocol])}")
    args.evaluation_pair = getattr(args, "evaluation_pair", None) or ("eval" if paper else "reward")
    if args.evaluation_pair not in {"reward", "eval"}:
        raise ValueError("Unknown evaluation pair")
    if args.evaluation_pair == "eval" and not paper:
        raise ValueError("Reporting accuracy on eval pairs requires plus-paper")
    prism = getattr(args, "dataset", None) == "prism"
    if getattr(args, "summary_task_version", None) is None:
        args.summary_task_version = ("fixed-prism-v1" if prism else "fixed-v1") if paper else "legacy"
    if args.summary_task_version not in SUMMARY_TASK_VERSIONS:
        raise ValueError("Unknown summary task version")
    if args.summary_task_version == "fixed-prism-v1" and not prism:
        raise ValueError("The PRISM fixed summary task requires the prism dataset")
    if not paper and args.summary_task_version != "legacy":
        raise ValueError("Fixed summary tasks require plus-paper")
    defaults = PAPER_DEFAULTS if paper else DEVELOPMENT_DEFAULTS
    requested_rounds = getattr(args, "rounds", None)
    for key, value in defaults.items():
        if getattr(args, key, None) is None:
            setattr(args, key, value)
    if paper and args.max_metric_calls is None:
        args.max_metric_calls = paper_search_budget(args.rollout_batch_size, args.reflection_minibatch_size)
    if args.search_objective not in SEARCH_OBJECTIVES:
        raise ValueError("Unknown search objective")
    if not paper:
        return
    args.reflection_policy_parser = PAPER_POLICY_PARSER
    args.reward_padding_side = "tokenizer_default"
    # Saved configurations predating this setting kept the final sampled token.
    args.plus_actor_postprocessing = True
    if getattr(args, "history_bundle", None):
        raise ValueError("plus-paper uses the released histories; expanded history bundles are incompatible")
    if args.train_limit or args.validation_limit or args.validation_fraction:
        raise ValueError("plus-paper uses the complete released train/test files without an additional split")
    if args.epochs != 1 or args.rollout_batch_size < 1 or args.batch_size < 1:
        raise ValueError("plus-paper requires one pass and positive rollout/RM batch sizes")
    if args.rollout_batch_size % args.batch_size:
        raise ValueError("The rollout batch must contain whole RM optimizer batches")
    source = Path(root) / "data/upstream/data" / args.dataset / "train.jsonl"
    with source.open() as handle:
        rows = sum(bool(line.strip()) for line in handle)
    rounds = rows // args.rollout_batch_size
    if rounds < 1:
        raise ValueError("The released training data do not fill one rollout batch")
    if requested_rounds is not None and requested_rounds != rounds:
        raise ValueError(f"plus-paper derives {rounds} rollout rounds from one pass; omit --rounds")
    args.rounds = rounds
    args.evaluate_test = True


def rollout_batches(train, args):
    """Match the authors' shuffled, drop-last rollout loader for one episode."""
    if getattr(args, "protocol", "development") != "plus-paper":
        return [train] * args.rounds, []
    import torch

    order = torch.randperm(len(train), generator=torch.Generator().manual_seed(args.seed)).tolist()
    size = args.rollout_batch_size
    used = len(order) // size * size
    batches = [[train[i] for i in order[start:start + size]] for start in range(0, used, size)]
    return batches, [train[i].example_id for i in order[used:]]


def recipe_details(args):
    """Record implicit implementation choices alongside the explicit CLI settings."""
    sampled = args.summary_temperature > 0
    paper = args.protocol == "plus-paper"
    selection = saved_selection_source(vars(args))
    padding_side = getattr(args, "reward_padding_side", "left")
    version = ("gepa-plus-2026-11-30-decoding-v3" if getattr(args, "plus_actor_postprocessing", False)
               else "gepa-plus-2026-11-23-decoding-v2")
    if padding_side == "tokenizer_default":
        version = "gepa-plus-2026-12-02-rm-padding-v4"
    reward_arithmetic = getattr(args, "reward_arithmetic", LEGACY_REWARD_ARITHMETIC)
    if reward_arithmetic == PLUS_REWARD_ARITHMETIC:
        version = "gepa-plus-2026-12-04-v5"
    return {
        "version": version,
        "protocol": args.protocol,
        "evaluation_pair": args.evaluation_pair,
        "training_feedback_pair": "reward", "reward_training_pair": "train",
        "selection_source": selection,
        "selection_pair": "reward",
        "test_evaluations": "final_round_only" if paper else "after_training",
        "reported_checkpoint": "final_post_update",
        "search_objective": args.search_objective,
        "reflection_policy_parser": getattr(args, "reflection_policy_parser", LEGACY_POLICY_PARSER),
        "summary_decoding": {
            "temperature": args.summary_temperature, "top_p": args.summary_top_p,
            "top_k": args.summary_top_k, "max_output_tokens": args.summary_tokens,
            "repetition_penalty": 1.0 if not paper and (sampled or args.generation_backend == "vllm")
                                  else "inherited_model_generation_config",
            "minimum_output_tokens": 1 if paper else 0,
            "replace_final_token_with_eos_at_cap": getattr(args, "plus_actor_postprocessing", False),
            "preserve_unmarked_leading_assistant": getattr(args, "plus_actor_postprocessing", False),
            "eos_source": "tokenizer.eos_token_id" if paper else "model_generation_config_with_tokenizer_fallback",
            "empty_summary_policy": "score_with_summary_prefix" if paper else "reject",
            "extraction": getattr(args, "summary_extraction", "completion"),
            "reuse": ("one_draw_per_history_and_instruction" if getattr(args, "summary_memoization", True)
                      else "fresh_generation_with_incoming_rollout_handoff" if paper else "fresh_generation"),
            "seed_policy": "prompt-sha256-v1" if sampled else None,
        },
        "reward_head": {"init_value_head": True, "initial_std": "1/(hidden_size+1)"},
        "reward_precision": {"parameters": "float32", "cuda_forward": "bfloat16"},
        "reward_arithmetic": reward_arithmetic,
        "reward_padding_side": padding_side,
        "rm_summary_timing": "before_prompt_update" if args.protocol == "plus-paper" else "after_prompt_update",
        "candidate_feasibility": "current_rollout_summaries" if paper else "training_summaries",
        "invalid_rollout_policy": ("fail_when_later_rollout_is_reached" if paper
                                   else "try_evaluated_candidates_in_objective_order_then_fail"),
    }
