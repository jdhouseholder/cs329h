"""Replay the PLUS evaluator on archived summaries and final project checkpoints.

Run with implementation/.venv/bin/python on the original CUDA backend. Writes
the per-dataset measurements to stdout and model-loading messages to stderr.
"""

import ast
from contextlib import redirect_stdout
from copy import deepcopy
import json
import os
from pathlib import Path
import re
import sys
from types import SimpleNamespace

import numpy as np
import torch
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# PLUS binds its logging stream when the model module is first imported.
with redirect_stdout(sys.stderr):
    from experiment.models import RewardModel
    from openrlhf.models import PairWiseLoss


def read(path):
    return json.loads(path.read_bytes())


def plus_evaluator():
    # Load the method used by eval_ppo without importing the distributed PPO trainer.
    path = ROOT / "plus/openrlhf/trainer/ppo_utils/personalized_experience_maker.py"
    tree = ast.parse(path.read_bytes())
    cls, = [node for node in tree.body
            if isinstance(node, ast.ClassDef) and node.name == "PersonalizedExperienceMaker"]
    method, = [node for node in cls.body
               if isinstance(node, ast.FunctionDef) and node.name == "evaluate_reward_model"]
    scope = dict(torch=torch, np=np, deepcopy=deepcopy, re=re, print=lambda *args: None)
    exec(compile(ast.Module([method], []), str(path), "exec"), scope)
    return scope[method.name]


@torch.no_grad()
def replay(entry, evaluate):
    dataset = entry["dataset"]
    run = (ROOT / "plots" / entry["path"]).resolve()
    predictions = read(run / "test-predictions.json")
    reward = RewardModel(str(run / "reward-model"), device="cuda", init_value_head=False)
    reward.model.requires_grad_(False)
    expected_hash = read(run / "metrics.json")["rounds"][-1]["rm_train"]["parameter_sha256"]
    if reward.parameter_fingerprint() != expected_hash:
        raise ValueError(f"{dataset}: final reward checkpoint differs")
    base = read(run / "execution-inputs.json")["models"]["reward"]["path"]
    tokenizer = AutoTokenizer.from_pretrained(base, local_files_only=True)
    reference = SimpleNamespace(reward_model=reward.model, reward_tokenizer=tokenizer,
                                prediction_reward_func=PairWiseLoss(), fin_eval_accs=[], fin_eval_rews=[])
    captured = {}

    def capture(module, args, kwargs, outputs):
        captured["ids"] = kwargs["input_ids"].cpu()
        captured["mask"] = kwargs["attention_mask"].cpu()
        captured["rewards"] = outputs.float().cpu().tolist()

    exact_layouts = exact_rewards = correct = ties = 0
    max_error = 0.0
    changed = []
    source = ROOT / "data/upstream/data" / dataset / "test.jsonl"
    with source.open("rb") as handle, reward.model.register_forward_hook(capture, with_kwargs=True):
        for index, (line, saved) in enumerate(zip(handle, predictions, strict=True), 1):
            row = json.loads(line)
            row_id = f"{dataset}/test/{index}"
            if row_id != saved["example_id"] or saved["scored_pair"] != "eval":
                raise ValueError(f"{row_id}: incorrect row or pair")
            summary = saved["summary"]
            prompt, chosen, rejected = (row[key] for key in ("eval_prompt", "eval_chosen", "eval_rejected"))
            local = reward._tokens(summary, prompt, chosen, rejected)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                evaluate(reference, [summary], [prompt], [rejected], [chosen], return_all=True)
            ids, mask = local["input_ids"].cpu(), local["attention_mask"].cpu()
            exact_layouts += torch.equal(ids, captured["ids"]) and torch.equal(mask, captured["mask"])
            for side in range(2):
                local_ids = ids[side][mask[side].bool()]
                upstream_ids = captured["ids"][side][captured["mask"][side].bool()]
                if not torch.equal(local_ids, upstream_ids):
                    raise ValueError(f"{row_id}: different nonpadding tokens on side {side}")
            before = (saved["chosen_reward"], saved["rejected_reward"])
            after = captured["rewards"]
            exact_rewards += sum(a == b for a, b in zip(before, after, strict=True))
            max_error = max(max_error, abs(before[0] - after[0]), abs(before[1] - after[1]))
            win = bool(reference.fin_eval_accs[-1].item())
            correct += win
            ties += after[0] == after[1]
            if win != (before[0] > before[1]):
                changed.append({"example_id": row_id, "archived_rewards": before, "reference_rewards": after})
    return {"dataset": dataset, "test_pairs": len(predictions), "archived_padding_side": reward.tokenizer.padding_side,
            "base_tokenizer_padding_side": tokenizer.padding_side, "matching_nonpadding_token_pairs": len(predictions),
            "matching_padded_input_pairs": exact_layouts, "matching_scalar_rewards": exact_rewards,
            "maximum_absolute_reward_difference": max_error, "strict_wins": correct, "exact_ties": ties,
            "changed_correctness": changed}


if __name__ == "__main__":
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    with redirect_stdout(sys.stderr):
        evaluate = plus_evaluator()
        results = [replay(entry, evaluate) for entry in read(ROOT / "plots/paper-runs.json")["runs"]]
    print(json.dumps(results, indent=2, allow_nan=False))
