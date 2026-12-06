"""Numerical parity with PLUS's actual pair-training method on a tiny CPU model.

This exercises the upstream method without importing its GPU-only module. The
small strategy below implements mean gradient accumulation explicitly; it does
not claim to test DeepSpeed kernels, distributed reduction, or BF16 arithmetic.
"""

import ast
from copy import deepcopy
import math
from pathlib import Path
import random
import re
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from transformers import get_scheduler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiment.models import RewardModel
from openrlhf.models import PairWiseLoss
from test_models import write_tiny_model


def upstream_train_reward_model():
    """Load the checked-in method body unchanged, rather than reimplement it."""
    path = ROOT / "plus/openrlhf/trainer/ppo_utils/personalized_experience_maker.py"
    module = ast.parse(path.read_text(), filename=str(path))
    matches = [node for node in ast.walk(module)
               if isinstance(node, ast.FunctionDef) and node.name == "train_reward_model"]
    if len(matches) != 1:
        raise AssertionError("Expected exactly one upstream train_reward_model method")
    namespace = {"torch": torch, "re": re, "deepcopy": deepcopy, "PairWiseLoss": PairWiseLoss}
    exec(compile(ast.Module(body=matches, type_ignores=[]), str(path), "exec"), namespace)
    return namespace["train_reward_model"]


class AccumulatingCPUStrategy:
    """Reference single-device update semantics for complete effective batches."""

    def __init__(self, batch_size):
        self.batch_size = batch_size
        self.microsteps = 0
        self.optimizer_steps = 0

    def backward(self, loss, model, optimizer):
        (loss / self.batch_size).backward()

    def optimizer_step(self, optimizer, model, scheduler):
        self.microsteps += 1
        if self.microsteps % self.batch_size == 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            self.optimizer_steps += 1


class RewardTrainingParityTests(unittest.TestCase):
    def test_upstream_tokens_losses_updates_and_schedule_across_phases(self):
        torch.set_num_threads(2)
        total_steps, batch_size, learning_rate = 8, 2, 1e-3
        pairs = [
            ("brief", "word10", "chosen brief", "rejected verbose"),
            ("verbose", "word11", "chosen verbose", "rejected"),
            ("brief", "word12", "chosen", "rejected verbose verbose"),
            ("verbose", "word13", "chosen brief verbose", ""),
            (" brief ", "word14 Assistant: word15 User: word16", "chosen", "rejected verbose"),
            ("verbose", "word17 word18", "chosen verbose verbose", "rejected brief"),
            ("brief verbose", "word19", "chosen word20", "rejected word21"),
            ("brief", "word22 word23", "chosen brief", "rejected verbose word24"),
        ]
        train_upstream = upstream_train_reward_model()

        with tempfile.TemporaryDirectory(prefix="cs329h-rm-parity-") as directory, \
                patch("experiment.models.event"):
            torch.manual_seed(192)
            write_tiny_model(directory)
            local = RewardModel(directory, device="cpu", max_length=256, learning_rate=learning_rate)
            reference_model = deepcopy(local.model)
            reference_optimizer = torch.optim.AdamW(
                reference_model.parameters(), lr=learning_rate, betas=(0.9, 0.95), weight_decay=0,
            )
            # Reproduce the scheduler construction in the PLUS training CLI.
            reference_scheduler = get_scheduler(
                "cosine_with_min_lr", reference_optimizer,
                num_warmup_steps=math.ceil(total_steps * 0.03), num_training_steps=total_steps,
                scheduler_specific_kwargs={"min_lr": learning_rate * 0.1},
            )
            local.configure_training(total_steps, schedule="plus")
            reference_loss = PairWiseLoss()
            strategy = AccumulatingCPUStrategy(batch_size)
            reference = SimpleNamespace(
                reward_model=reference_model, reward_tokenizer=deepcopy(local.tokenizer),
                prediction_reward_func=reference_loss, reward_optim=reference_optimizer,
                reward_scheduler=reference_scheduler, strategy=strategy,
            )

            traces = {name: {"tokens": [], "losses": [], "updates": []} for name in ("local", "reference")}
            handles = []

            def capture(name, model, loss_fn, optimizer):
                def inputs(module, args, kwargs):
                    traces[name]["tokens"].append({
                        key: kwargs[key].detach().clone() for key in ("input_ids", "attention_mask")
                    })

                def loss(module, args, output):
                    traces[name]["losses"].append(output.detach().clone())

                def update(optim, args, kwargs):
                    traces[name]["updates"].append({
                        "lr": optim.param_groups[0]["lr"],
                        "gradients": [parameter.grad.detach().clone() for parameter in model.parameters()],
                    })

                handles.extend((model.register_forward_pre_hook(inputs, with_kwargs=True),
                                loss_fn.register_forward_hook(loss), optimizer.register_step_pre_hook(update)))

            capture("local", local.model, local.loss_fn, local.optimizer)
            capture("reference", reference_model, reference_loss, reference_optimizer)
            try:
                for phase_seed in (42, 43):
                    metrics = local.train_pairs(pairs, epochs=1, batch_size=batch_size, seed=phase_seed)
                    self.assertEqual(metrics["optimizer_steps"], 4)
                    order = list(range(len(pairs)))
                    random.Random(phase_seed).shuffle(order)
                    ordered = [pairs[index] for index in order]
                    # These upstream CUDA housekeeping calls do not affect its
                    # tensor operations, which use the model's actual CPU device.
                    with patch("torch.cuda.current_device", return_value=0), patch("torch.cuda.empty_cache"):
                        train_upstream(
                            reference, [pair[0] for pair in ordered], [pair[1] for pair in ordered],
                            [pair[3] for pair in ordered], [pair[2] for pair in ordered],
                        )
                    torch.testing.assert_close(local.model.state_dict(), reference_model.state_dict(), rtol=0, atol=0)
                    # Includes Adam step counters and both first/second moments;
                    # an optimizer reset between phases must fail this check.
                    torch.testing.assert_close(local.optimizer.state_dict(), reference_optimizer.state_dict(), rtol=0, atol=0)
                    self.assertEqual(local.scheduler.get_last_lr(), reference_scheduler.get_last_lr())
            finally:
                for handle in handles:
                    handle.remove()

            self.assertEqual(strategy.optimizer_steps, total_steps)
            self.assertEqual(len(traces["local"]["tokens"]), 16)
            self.assertEqual(len(traces["local"]["losses"]), 16)
            self.assertEqual(len(traces["local"]["updates"]), total_steps)
            torch.testing.assert_close(traces["local"], traces["reference"], rtol=0, atol=0)
            # Independent expected LR values catch stepping on microbatches or
            # restarting warmup at the second phase, even if losses happen to agree.
            expected_used_lrs = [0.0] + [
                learning_rate * (0.1 + 0.9 * (1 + math.cos(math.pi * (step - 1) / 7)) / 2)
                for step in range(1, total_steps)
            ]
            for update, expected in zip(traces["local"]["updates"], expected_used_lrs, strict=True):
                self.assertAlmostEqual(update["lr"], expected, places=12)
            self.assertAlmostEqual(local.scheduler.get_last_lr()[0], learning_rate * 0.1, places=12)


if __name__ == "__main__":
    unittest.main()
