"""Shared preference diagnostics and GEPA fitness, matching the PRISM run."""

import math


SEARCH_OBJECTIVES = ("probability", "log_probability")
DEFAULT_SEARCH_OBJECTIVE = "log_probability"
LEGACY_REWARD_ARITHMETIC = "legacy-v1"
PLUS_REWARD_ARITHMETIC = "plus-bf16-v1"
REWARD_ARITHMETIC = (LEGACY_REWARD_ARITHMETIC, PLUS_REWARD_ARITHMETIC)
# Match PRISM's PLUS reward floor; retain the unclipped log probability in reports.
LOG_PROBABILITY_FLOOR = -10.0


def preference_scores(margin, search_objective=DEFAULT_SEARCH_OBJECTIVE):
    """Historical full-precision diagnostics for saved runs without an arithmetic version."""
    if search_objective not in SEARCH_OBJECTIVES:
        raise ValueError(f"Unknown search objective: {search_objective}")
    if not math.isfinite(margin):
        raise ValueError("Nonfinite reward margin")
    exponential = math.exp(-abs(margin))
    probability = 1.0 / (1.0 + exponential) if margin >= 0 else exponential / (1.0 + exponential)
    # Computing log(sigmoid(margin)) directly can underflow for negative margins.
    log_probability = min(margin, 0.0) - math.log1p(exponential)
    return {
        "accuracy": float(margin > 0),
        "probability": probability,
        "log_probability": log_probability,
        "search_objective": search_objective,
        "search_score": (max(LOG_PROBABILITY_FLOOR, log_probability)
                         if search_objective == "log_probability" else probability),
    }


def pair_preference_scores(chosen, rejected, search_objective=DEFAULT_SEARCH_OBJECTIVE,
                           reward_arithmetic=LEGACY_REWARD_ARITHMETIC):
    """Score a pair in its run's precision. Compare the original rewards for accuracy."""
    if reward_arithmetic == LEGACY_REWARD_ARITHMETIC:
        return preference_scores(chosen - rejected, search_objective)
    if reward_arithmetic != PLUS_REWARD_ARITHMETIC:
        raise ValueError(f"Unknown reward arithmetic: {reward_arithmetic}")
    if search_objective not in SEARCH_OBJECTIVES:
        raise ValueError(f"Unknown search objective: {search_objective}")
    import torch

    # PLUS's BF16 reward engine returns both head outputs in BF16. PairWiseLoss
    # subtracts those tensors and applies logsigmoid before conversion to float.
    pair = torch.tensor([chosen, rejected], dtype=torch.bfloat16, device="cpu")
    margin = pair[0] - pair[1]
    if not torch.isfinite(margin).item():
        raise ValueError("Nonfinite BF16 reward margin")
    log_probability = torch.nn.functional.logsigmoid(margin).item()
    probability = torch.sigmoid(margin).item()
    return {
        "accuracy": float(chosen > rejected),
        "probability": probability,
        "log_probability": log_probability,
        "search_objective": search_objective,
        "search_score": (max(LOG_PROBABILITY_FLOOR, log_probability)
                         if search_objective == "log_probability" else probability),
    }
