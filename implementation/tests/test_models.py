"""Backend checks with a tiny local Qwen and tokenizer; no network or GPU."""

from copy import deepcopy
import json
import math
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch
from huggingface_hub import snapshot_download
from huggingface_hub.utils import LocalEntryNotFoundError
from openrlhf.models import PairWiseLoss
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiment.models import REFLECTION_SYSTEM, FrozenLM, ReflectionOutputError, RewardModel, local_model_path, reward_messages
from experiment.scoring import PLUS_REWARD_ARITHMETIC
from experiment.summary import SUMMARY_CONTRACT, SummaryOutputError


def write_tiny_model(path):
    words = ["<pad>", "<bos>", "<eos>", "<unk>", "chosen", "rejected", "user", "assistant", "brief", "verbose"]
    words += [f"word{index}" for index in range(10, 32)]
    tokenizer = Tokenizer(models.WordLevel({word: index for index, word in enumerate(words)}, unk_token="<unk>"))
    tokenizer.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    fast = PreTrainedTokenizerFast(
        tokenizer_object=tokenizer, pad_token="<pad>", bos_token="<bos>", eos_token="<eos>", unk_token="<unk>",
        chat_template=(
            "{{bos_token}} {% for message in messages %}{{message['role']}} {{message['content']}} "
            "{{eos_token}} {% endfor %}{% if add_generation_prompt %}assistant {% endif %}"
        ),
    )
    fast.save_pretrained(path)
    config = Qwen2Config(
        vocab_size=32, hidden_size=32, intermediate_size=64, num_hidden_layers=1,
        num_attention_heads=2, num_key_value_heads=2, max_position_embeddings=256,
        bos_token_id=1, eos_token_id=2, pad_token_id=0,
    )
    Qwen2ForCausalLM(config).save_pretrained(path)


class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        torch.manual_seed(42)
        cls.directory = tempfile.TemporaryDirectory(prefix="cs329h-model-test-")
        cls.base = Path(cls.directory.name) / "base"
        write_tiny_model(cls.base)

    @classmethod
    def tearDownClass(cls):
        cls.directory.cleanup()

    def reward(self):
        return RewardModel(str(self.base), device="cpu", max_length=256, learning_rate=1e-3)

    def test_existing_model_directory_loads_without_any_hub_calls(self):
        with patch("experiment.models.snapshot_download", side_effect=AssertionError("Hub lookup forbidden")), \
                patch("requests.sessions.Session.request", side_effect=AssertionError("HTTP request forbidden")):
            self.assertEqual(local_model_path(self.base), self.base.resolve())
            frozen = FrozenLM(str(self.base), device="cpu", summary_max_new_tokens=2, reflection_max_new_tokens=3)
            reward = self.reward()
            self.assertIsNone(frozen.model_revision)
            self.assertIsNone(reward.model_revision)
            self.assertEqual(next(frozen.model.parameters()).device.type, "cpu")
            self.assertEqual(next(reward.model.parameters()).device.type, "cpu")

    def test_cached_model_id_resolves_to_local_snapshot_and_preserves_revision(self):
        revision = "a" * 40
        cache = Path(self.directory.name) / "hub"
        repository = cache / "models--example--cached-model"
        snapshot = repository / "snapshots" / revision
        shutil.copytree(self.base, snapshot)
        (repository / "refs").mkdir()
        (repository / "refs" / "main").write_text(revision)
        with patch("huggingface_hub.constants.HF_HUB_CACHE", str(cache)), \
                patch("experiment.models.snapshot_download", wraps=snapshot_download) as resolve, \
                patch("requests.sessions.Session.request", side_effect=AssertionError("HTTP request forbidden")):
            frozen = FrozenLM("example/cached-model", device="cpu", summary_max_new_tokens=2, reflection_max_new_tokens=3)
            reward = RewardModel("example/cached-model", device="cpu", max_length=256)
            self.assertEqual(resolve.call_count, 2)
            for call in resolve.call_args_list:
                self.assertEqual(call.kwargs, {"repo_id": "example/cached-model", "local_files_only": True})
            self.assertEqual(frozen.model_revision, revision)
            self.assertEqual(reward.model_revision, revision)
            self.assertTrue(torch.isfinite(torch.tensor(reward.score(None, "question", "chosen", "rejected"))).all())

    def test_missing_cache_gives_download_instruction_without_network(self):
        with patch("experiment.models.snapshot_download", side_effect=LocalEntryNotFoundError("not cached")) as resolve, \
                patch("requests.sessions.Session.request", side_effect=AssertionError("HTTP request forbidden")):
            with self.assertRaisesRegex(FileNotFoundError, "scripts/download-models.sh"):
                local_model_path("example/missing-model")
            resolve.assert_called_once_with(repo_id="example/missing-model", local_files_only=True)

    def test_plus_chat_format_and_no_summary(self):
        prompt = "first question Assistant: previous answer User: next question"
        messages = reward_messages("brief", prompt, "chosen")
        self.assertEqual(messages, [
            {"role": "user", "content": "Here is the summary of my preferences based on previous conversations: brief "
             "In the following conversation, keep this in mind to personalize your response.\n\nfirst question"},
            {"role": "assistant", "content": "previous answer"},
            {"role": "user", "content": "next question"},
            {"role": "assistant", "content": "chosen"},
        ])
        self.assertEqual(reward_messages(None, "question", "chosen"), [
            {"role": "user", "content": "question"}, {"role": "assistant", "content": "chosen"}
        ])

    def test_reward_update_and_checkpoint_round_trip(self):
        backend = self.reward()
        before_head = backend.model.score.weight.detach().clone()
        before_backbone = backend.model.model.embed_tokens.weight.detach().clone()
        pair = ("brief", "question", "chosen brief", "rejected verbose")
        metrics = backend.train_pairs([pair] * 3, batch_size=2)
        self.assertEqual(metrics["optimizer_steps"], 2)
        self.assertEqual(metrics["examples"], 3)
        self.assertFalse(torch.equal(before_head, backend.model.score.weight))
        self.assertFalse(torch.equal(before_backbone, backend.model.model.embed_tokens.weight))
        self.assertEqual(backend.model.score.weight.dtype, torch.float32)
        self.assertFalse(backend.model.training)
        scores = backend.score(*pair)
        checkpoint = Path(self.directory.name) / "reward"
        backend.save(checkpoint)
        with patch("experiment.models.get_llm_for_sequence_regression") as load:
            with self.assertRaisesRegex(ValueError, "retain the trained backbone"):
                RewardModel(str(checkpoint), device="cpu", max_length=256)
            load.assert_not_called()
        restored = RewardModel(str(checkpoint), device="cpu", max_length=256, init_value_head=False)
        torch.testing.assert_close(torch.tensor(scores), torch.tensor(restored.score(*pair)))

    def test_paper_rm_update_uses_native_bf16_loss_and_gradients(self):
        backend = RewardModel(str(self.base), device="cpu", max_length=256,
                              reward_arithmetic=PLUS_REWARD_ARITHMETIC)
        pair = ("brief", "question", "chosen brief", "rejected verbose")
        # Capture the derivatives *before* clipping/Adam on the actual training
        # path, then compare to the released loss on those same native scores.
        observations = []

        def compare_gradients(module, args, output):
            chosen, rejected = args
            self.assertEqual(chosen.dtype, torch.bfloat16)
            self.assertEqual(rejected.dtype, torch.bfloat16)
            self.assertEqual(output.dtype, torch.bfloat16)
            reference_chosen = chosen.detach().requires_grad_()
            reference_rejected = rejected.detach().requires_grad_()
            reference = PairWiseLoss()(reference_chosen, reference_rejected)
            expected = torch.autograd.grad(reference.float() / 2, (reference_chosen, reference_rejected))
            for tensor, gradient in zip(args, expected, strict=True):
                def check(actual, expected=gradient):
                    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                    observations.append(actual.item())
                tensor.register_hook(check)
            self.assertEqual(output.item(), reference.item())

        hook = backend.loss_fn.register_forward_hook(compare_gradients)
        try:
            pair_scores = backend.score(*pair)
            expected = -torch.nn.functional.logsigmoid(
                torch.tensor(pair_scores[0], dtype=torch.bfloat16) - torch.tensor(pair_scores[1], dtype=torch.bfloat16)
            ).item()
            metrics = backend.train_pairs([pair, pair], batch_size=2)
            self.assertEqual(metrics["loss"], expected)
        finally:
            hook.remove()
        self.assertEqual(len(observations), 4)
        self.assertEqual(backend.model.score.weight.dtype, torch.float32)

    def test_fresh_training_rejects_known_regression_checkpoints_before_loading(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            for architecture in ("RewardModel", "CriticModel", "Qwen2ForSequenceClassification"):
                with self.subTest(architecture=architecture):
                    (path / "config.json").write_text(json.dumps({"architectures": [architecture]}))
                    with patch("experiment.models.get_llm_for_sequence_regression") as load:
                        with self.assertRaisesRegex(ValueError, "Fresh reward training requires a base"):
                            RewardModel(str(path), device="cpu")
                        load.assert_not_called()

    def test_new_run_does_not_inherit_trained_parameters_or_optimizer_state(self):
        torch.manual_seed(42)
        first = self.reward()
        initial = first.parameter_fingerprint()
        first.configure_training(2, schedule="plus")
        first.train_pairs([("brief", "question", "chosen brief", "rejected verbose")] * 2,
                          batch_size=1)
        self.assertNotEqual(first.parameter_fingerprint(), initial)
        self.assertTrue(first.optimizer.state)
        self.assertEqual(first.global_optimizer_steps, 2)

        torch.manual_seed(42)
        fresh = self.reward()
        self.assertEqual(fresh.parameter_fingerprint(), initial)
        self.assertEqual(len(fresh.optimizer.state), 0)
        self.assertEqual(fresh.global_optimizer_steps, 0)
        self.assertIsNone(fresh.scheduler)
        self.assertIsNone(fresh.training_plan)

    def test_partial_accumulation_batch_is_mean_normalized(self):
        first, repeated = self.reward(), self.reward()
        repeated.model.load_state_dict(deepcopy(first.model.state_dict()))
        # SGD exposes scale errors directly; Adam nearly cancels a uniform
        # gradient rescaling on its first step and amplifies near-zero noise.
        first.optimizer = torch.optim.SGD(first.model.parameters(), lr=1e-3)
        repeated.optimizer = torch.optim.SGD(repeated.model.parameters(), lr=1e-3)
        pair = ("brief", "question", "chosen brief", "rejected verbose")
        first.train_pairs([pair], batch_size=1)
        repeated.train_pairs([pair] * 3, batch_size=16)
        for left, right in zip(first.model.parameters(), repeated.model.parameters(), strict=True):
            torch.testing.assert_close(left, right, atol=1e-6, rtol=1e-5)

    def test_plus_schedule_and_adam_state_continue_across_training_phases(self):
        whole, phased = self.reward(), self.reward()
        phased.model.load_state_dict(deepcopy(whole.model.state_dict()))
        plan = whole.configure_training(8, schedule="plus")
        phased.configure_training(8, schedule="plus")
        self.assertEqual(json.loads(json.dumps(plan)), plan)
        self.assertEqual(plan["warmup_steps"], 1)
        self.assertEqual(plan["total_optimizer_steps"], 8)
        self.assertEqual(plan["betas"], [0.9, 0.95])
        self.assertEqual(plan["eps"], 1e-8)
        self.assertEqual(plan["weight_decay"], 0)
        pair = ("brief", "question", "chosen brief", "rejected verbose")
        complete = whole.train_pairs([pair] * 16, batch_size=2)
        scheduler = phased.scheduler
        first = phased.train_pairs([pair] * 8, batch_size=2)
        scheduler_state = deepcopy(scheduler.state_dict())
        phased.score(*pair)
        self.assertEqual(scheduler.state_dict(), scheduler_state)
        self.assertEqual(phased.global_optimizer_steps, 4)
        second = phased.train_pairs([pair] * 8, batch_size=2)
        self.assertIs(phased.scheduler, scheduler)
        expected_lrs = [0.0] + [
            1e-3 * (0.1 + 0.45 * (1 + math.cos(math.pi * (step - 1) / 7)))
            for step in range(1, 8)
        ]
        combined_lrs = first["learning_rates_used"] + second["learning_rates_used"]
        for actual, expected in zip(combined_lrs, expected_lrs, strict=True):
            self.assertAlmostEqual(actual, expected, places=14)
        self.assertEqual(combined_lrs, complete["learning_rates_used"])
        self.assertEqual((first["global_step_before"], first["global_step_after"]), (0, 4))
        self.assertEqual((second["global_step_before"], second["global_step_after"]), (4, 8))
        self.assertAlmostEqual(second["next_learning_rate"], 1e-4)
        self.assertEqual(phased.global_optimizer_steps, 8)
        self.assertEqual(scheduler.last_epoch, 8)
        for left, right in zip(whole.model.parameters(), phased.model.parameters(), strict=True):
            torch.testing.assert_close(left, right, rtol=0, atol=0)
            for name in ("step", "exp_avg", "exp_avg_sq"):
                torch.testing.assert_close(whole.optimizer.state[left][name], phased.optimizer.state[right][name],
                                           rtol=0, atol=0)

    def test_zero_lr_warmup_updates_moments_and_logs_used_lr_before_next_lr(self):
        backend = self.reward()
        backend.configure_training(2, schedule="plus")
        before = {name: parameter.detach().clone() for name, parameter in backend.model.named_parameters()}
        pair = ("brief", "question", "chosen brief", "rejected verbose")
        with patch("experiment.models.event") as log:
            result = backend.train_pairs([pair], batch_size=1)
        for name, parameter in backend.model.named_parameters():
            torch.testing.assert_close(parameter, before[name], rtol=0, atol=0)
        self.assertTrue(any(torch.count_nonzero(state["exp_avg"]).item()
                            for state in backend.optimizer.state.values()))
        self.assertEqual(result["learning_rates_used"], [0.0])
        self.assertEqual(result["next_learning_rate"], 1e-3)
        steps = [call.kwargs for call in log.call_args_list if call.args[1] == "Optimizer step complete"]
        self.assertEqual(len(steps), 1)
        self.assertEqual(steps[0]["learning_rate"], 0.0)
        self.assertEqual(steps[0]["next_learning_rate"], 1e-3)
        self.assertEqual(steps[0]["global_step"], 1)

    def test_training_plan_rejects_overrun_before_any_model_or_optimizer_mutation(self):
        backend = self.reward()
        backend.configure_training(2, schedule="plus")
        pair = ("brief", "question", "chosen brief", "rejected verbose")
        backend.train_pairs([pair], batch_size=1)
        before = backend.parameter_fingerprint()
        scheduler_state = deepcopy(backend.scheduler.state_dict())
        caller_rng = torch.get_rng_state().clone()
        lr = backend.optimizer.param_groups[0]["lr"]
        with patch.object(backend.optimizer, "step", wraps=backend.optimizer.step) as step, \
                patch.object(backend, "_rewards", wraps=backend._rewards) as rewards:
            with self.assertRaisesRegex(ValueError, "exceed its planned optimizer updates"):
                backend.train_pairs([pair] * 3, batch_size=2)
        step.assert_not_called()
        rewards.assert_not_called()
        self.assertEqual(backend.parameter_fingerprint(), before)
        self.assertEqual(backend.scheduler.state_dict(), scheduler_state)
        self.assertEqual(backend.optimizer.param_groups[0]["lr"], lr)
        self.assertEqual(backend.global_optimizer_steps, 1)
        self.assertTrue(torch.equal(torch.get_rng_state(), caller_rng))
        self.assertFalse(backend.model.training)

    def test_training_plan_validation_and_constant_schedule(self):
        backend = self.reward()
        for total_steps in (0, -1, 1.5, True):
            with self.assertRaisesRegex(ValueError, "total_steps must be a positive integer"):
                backend.configure_training(total_steps, schedule="plus")
        with self.assertRaisesRegex(ValueError, "Reward schedule"):
            backend.configure_training(2, schedule="unsupported")
        self.assertIsNone(backend.training_plan)
        self.assertEqual(backend.optimizer.param_groups[0]["lr"], 1e-3)
        plan = backend.configure_training(2)
        self.assertEqual(plan["schedule"], "constant")
        self.assertEqual(plan["warmup_steps"], 0)
        self.assertIsNone(backend.scheduler)
        # A caller's copy of the plan must not change the backend's budget.
        plan["total_optimizer_steps"] = 1
        with self.assertRaisesRegex(ValueError, "configured once"):
            backend.configure_training(3, schedule="plus")
        pair = ("brief", "question", "chosen brief", "rejected verbose")
        result = backend.train_pairs([pair] * 3, batch_size=2)
        self.assertEqual(result["optimizer_steps"], 2)
        self.assertEqual(result["learning_rates_used"], [1e-3, 1e-3])
        self.assertEqual(result["next_learning_rate"], 1e-3)
        unconfigured = self.reward()
        unconfigured.train_pairs([pair], batch_size=1)
        with self.assertRaisesRegex(ValueError, "before any optimizer updates"):
            unconfigured.configure_training(3, schedule="plus")

    def test_one_update_plus_plan_is_rejected_without_mutation(self):
        backend = self.reward()
        before = backend.parameter_fingerprint()
        optimizer_state = deepcopy(backend.optimizer.state_dict())
        caller_rng = torch.get_rng_state().clone()
        with patch("experiment.models.get_scheduler", side_effect=AssertionError("Must reject before scheduling")):
            with self.assertRaisesRegex(ValueError, "first warmup update uses LR zero.*cannot learn"):
                backend.configure_training(1, schedule="plus")
        self.assertIsNone(backend.scheduler)
        self.assertIsNone(backend.training_plan)
        self.assertEqual(backend.global_optimizer_steps, 0)
        self.assertEqual(backend.parameter_fingerprint(), before)
        self.assertEqual(backend.optimizer.state_dict(), optimizer_state)
        self.assertTrue(torch.equal(torch.get_rng_state(), caller_rng))
        # The rejected request must not prevent a valid plan being configured.
        backend.configure_training(2, schedule="plus")
        self.assertEqual(backend.training_plan["total_optimizer_steps"], 2)

    def test_seeded_reward_initialization_repeats_every_parameter(self):
        torch.manual_seed(128)
        first = self.reward()
        torch.rand(37)
        torch.manual_seed(128)
        repeated = self.reward()
        self.assertEqual(first.parameter_fingerprint(), repeated.parameter_fingerprint())
        for left, right in zip(first.model.parameters(), repeated.model.parameters(), strict=True):
            self.assertTrue(torch.equal(left, right))

        torch.manual_seed(129)
        changed = self.reward()
        self.assertFalse(torch.equal(first.model.score.weight, changed.model.score.weight))
        self.assertTrue(torch.equal(first.model.model.embed_tokens.weight, changed.model.model.embed_tokens.weight))
        self.assertNotEqual(first.parameter_fingerprint(), changed.parameter_fingerprint())

    def test_training_seed_isolates_dropout_from_external_rng(self):
        torch.manual_seed(128)
        first = self.reward()
        torch.manual_seed(128)
        repeated = self.reward()
        changed = self.reward()
        changed.model.load_state_dict(deepcopy(first.model.state_dict()))
        for backend in (first, repeated, changed):
            # Exercise actual stochastic Qwen attention and gradient checkpointing.
            for layer in backend.model.model.layers:
                layer.self_attn.attention_dropout = 0.25
        pairs = [
            ("brief", "question", "chosen brief", "rejected verbose"),
            ("brief", "another question", "chosen", "rejected verbose verbose"),
            ("verbose", "question", "chosen verbose", "rejected"),
        ]
        torch.manual_seed(900)
        caller_rng = torch.get_rng_state().clone()
        first_metrics = first.train_pairs(pairs, epochs=2, batch_size=2, seed=77)
        self.assertTrue(torch.equal(caller_rng, torch.get_rng_state()))
        torch.manual_seed(901)
        caller_rng = torch.get_rng_state().clone()
        repeated_metrics = repeated.train_pairs(pairs, epochs=2, batch_size=2, seed=77)
        self.assertTrue(torch.equal(caller_rng, torch.get_rng_state()))
        self.assertEqual(first_metrics, repeated_metrics)
        self.assertEqual(first.parameter_fingerprint(), repeated.parameter_fingerprint())
        changed.train_pairs(pairs, epochs=2, batch_size=2, seed=78)
        self.assertNotEqual(first.parameter_fingerprint(), changed.parameter_fingerprint())

    def test_failed_training_restores_external_rng_and_evaluation_mode(self):
        backend = self.reward()
        backend.max_length = 1
        caller_rng = torch.get_rng_state().clone()
        with self.assertRaisesRegex(ValueError, "No response or context was truncated"):
            backend.train_pairs([(None, "question", "chosen", "rejected")], seed=1234)
        self.assertTrue(torch.equal(caller_rng, torch.get_rng_state()))
        self.assertFalse(backend.model.training)

    def test_fingerprint_covers_entire_backbone_and_head_without_changing_rng(self):
        backend = self.reward()
        caller_rng = torch.get_rng_state().clone()
        original = backend.parameter_fingerprint()
        with torch.no_grad():
            for parameter in backend.model.parameters():
                # Change the last element of every tensor, one at a time.
                original_value = parameter.view(-1)[-1].clone()
                parameter.view(-1)[-1] += 1
                self.assertNotEqual(original, backend.parameter_fingerprint())
                parameter.view(-1)[-1] = original_value
        self.assertEqual(original, backend.parameter_fingerprint())
        self.assertTrue(torch.equal(caller_rng, torch.get_rng_state()))

    def test_empty_dispreferred_response_can_be_scored_and_trained(self):
        backend = self.reward()
        pair = ("brief", "question", "chosen brief", "")
        self.assertEqual(reward_messages(*pair[:2], "")[-1], {"role": "assistant", "content": ""})
        scores = backend.score(*pair)
        self.assertTrue(torch.isfinite(torch.tensor(scores)).all())
        before = backend.model.score.weight.detach().clone()
        metrics = backend.train_pairs([pair], batch_size=1)
        self.assertEqual(metrics["examples"], 1)
        self.assertEqual(metrics["optimizer_steps"], 1)
        self.assertFalse(torch.equal(before, backend.model.score.weight))

    def test_paper_reward_padding_uses_the_tokenizer_default_and_survives_reload(self):
        paper = RewardModel(str(self.base), device="cpu", padding_side="tokenizer_default")
        legacy = self.reward()
        inputs = ("brief", "word10", "chosen", "rejected verbose verbose")
        right = paper._tokens(*inputs)
        left = legacy._tokens(*inputs)
        self.assertEqual((paper.tokenizer.padding_side, legacy.tokenizer.padding_side), ("right", "left"))
        self.assertEqual(right["attention_mask"][0, -1].item(), 0)
        self.assertEqual(left["attention_mask"][0, 0].item(), 0)
        with tempfile.TemporaryDirectory() as tmp:
            checkpoint = Path(tmp)
            paper.save(checkpoint)
            restored = RewardModel(str(checkpoint), device="cpu", init_value_head=False)
            self.assertTrue(torch.equal(restored._tokens(*inputs)["input_ids"], right["input_ids"]))
            self.assertEqual(paper.score(*inputs), restored.score(*inputs))
            config = checkpoint / "tokenizer_config.json"
            values = json.loads(config.read_text())
            self.assertEqual(values.pop("padding_side"), "right")
            config.write_text(json.dumps(values))
            historical = RewardModel(str(checkpoint), device="cpu", init_value_head=False)
            self.assertTrue(torch.equal(historical._tokens(*inputs)["input_ids"], left["input_ids"]))

    def test_padding_matches_individually_scored_sequences(self):
        backend = self.reward()
        tokens = backend._tokens("brief", "question", "chosen", "rejected verbose verbose verbose")
        with torch.no_grad():
            batched = backend._rewards(tokens)
            for index in range(2):
                active = tokens["attention_mask"][index].bool()
                ids = tokens["input_ids"][index, active].unsqueeze(0)
                single = backend.model(input_ids=ids, attention_mask=torch.ones_like(ids))
                torch.testing.assert_close(batched[index], single[0])

    def test_frozen_summary_and_reflection_share_model_without_mutating_history(self):
        lm = FrozenLM(str(self.base), device="cpu", max_input_tokens=240,
                      summary_max_new_tokens=2, reflection_max_new_tokens=3)
        history = [{"role": "user", "content": "historical preferences"}]
        original = deepcopy(history)
        before = [parameter.detach().clone() for parameter in lm.model.parameters()]

        def complete(**kwargs):
            return torch.cat((kwargs["input_ids"], torch.tensor([[8]])), dim=1)

        with patch.object(lm.model, "generate", side_effect=complete) as generate, \
                patch("experiment.models.event") as log:
            self.assertEqual(lm.summarize(history, "summarize briefly"), "brief")
            self.assertEqual(lm("reflect on feedback"), "```\n\n```")
            self.assertEqual(lm([{"role": "user", "content": "reflect"}]), "```\n\n```")
            self.assertEqual([call.kwargs["max_new_tokens"] for call in generate.call_args_list], [2, 3, 3])
            self.assertTrue(all(call.kwargs["do_sample"] is False for call in generate.call_args_list))
            reflections = [call.kwargs for call in log.call_args_list if call.args[0] == "reflection.output"]
            self.assertEqual(reflections, [{"raw_output": "brief"}, {"raw_output": "brief"}])
        self.assertEqual(history, original)
        self.assertTrue(all(not parameter.requires_grad for parameter in lm.model.parameters()))
        for old, new in zip(before, lm.model.parameters(), strict=True):
            self.assertTrue(torch.equal(old, new))

    def test_summary_uses_separate_request_and_normalizes_to_49_body_words(self):
        lm = FrozenLM(str(self.base), device="cpu", max_input_tokens=240,
                      summary_max_new_tokens=2, reflection_max_new_tokens=3)
        history = [{"role": "user", "content": "historical preferences"}]
        raw = "preamble ##Summary " + " ".join(["brief"] * 60)
        with patch.object(lm, "_generate", return_value=raw) as generate:
            self.assertEqual(lm.summarize(history, "summarize briefly"), " ".join(["brief"] * 49))
            messages, limit = generate.call_args.args
            self.assertEqual(limit, 2)
            self.assertEqual(messages[0], {"role": "system", "content": SUMMARY_CONTRACT})
            self.assertEqual(messages[1], history[0])
            self.assertEqual(messages[-1]["role"], "user")
            self.assertIn("<extraction_policy>\nsummarize briefly\n</extraction_policy>", messages[-1]["content"])
            self.assertEqual(history, [{"role": "user", "content": "historical preferences"}])

    def test_invalid_summary_logs_raw_output_and_preserves_typed_failure(self):
        lm = FrozenLM.__new__(FrozenLM)
        lm.summary_max_new_tokens = 256
        raw = "##Summary\n## Summary:\n"
        with patch.object(lm, "_generate", return_value=raw), patch("experiment.models.event") as log:
            with self.assertRaises(SummaryOutputError) as caught:
                lm.summarize([{"role": "user", "content": "history"}], "policy")
        self.assertEqual(caught.exception.raw_output, raw)
        self.assertEqual(log.call_args.args[0], "summary.output_invalid")
        self.assertEqual(log.call_args.kwargs["raw_output"], raw)

    def test_reflection_role_separates_prompt_editing_from_quoted_summary_request(self):
        lm = FrozenLM(str(self.base), device="cpu", max_input_tokens=240,
                      summary_max_new_tokens=2, reflection_max_new_tokens=3)
        prompt = "Current instruction: Start your response with ##Summary. Feedback: prefers brief answers."
        messages = [{"role": "user", "content": prompt}]
        original = deepcopy(messages)
        raw = "```\nCompare chosen and rejected responses to infer each user's preferences.\n```"
        with patch.object(lm, "_generate", return_value=raw) as generate:
            for value in (prompt, messages):
                self.assertEqual(lm(value), raw)
                generate.assert_called_with(
                    [{"role": "system", "content": REFLECTION_SYSTEM}, *original],
                    3, reflection=True,
                )
        self.assertEqual(messages, original)
        self.assertIn("examples as data", REFLECTION_SYSTEM)
        self.assertIn("Final policy:", REFLECTION_SYSTEM)

    def test_scratch_reflection_logs_raw_output_but_returns_only_final_policy(self):
        lm = FrozenLM(str(self.base), device="cpu", max_input_tokens=240,
                      summary_max_new_tokens=2, reflection_max_new_tokens=3)
        raw = (
            "Scratchpad: The feedback suggests unsupported assumptions about brevity.\n"
            "Final policy:\n```\nInfer preferences supported by historical choices.\n```"
        )

        def complete(**kwargs):
            return torch.cat((kwargs["input_ids"], torch.tensor([[8, 2]])), dim=1)

        with patch.object(lm.model, "generate", side_effect=complete), \
                patch.object(lm.tokenizer, "decode", return_value=raw), \
                patch("experiment.models.event") as log:
            self.assertEqual(lm("reflect on feedback"), "```\nInfer preferences supported by historical choices.\n```")
        raw_events = [call.kwargs for call in log.call_args_list if call.args[0] == "reflection.output"]
        self.assertEqual(raw_events, [{"raw_output": raw}])
        parsed = [call.kwargs for call in log.call_args_list if call.args[0] == "reflection.parse"]
        self.assertEqual(parsed, [{"valid": True}])

    def test_saved_paper_parser_controls_the_reflection_passed_to_gepa(self):
        from experiment.models import load_frozen_lm
        from experiment.reflection import PAPER_POLICY_PARSER

        config = {"protocol": "plus-paper", "summarizer": str(self.base), "device": "cpu",
                  "max_input_tokens": 240, "summary_tokens": 2, "reflection_tokens": 3}
        raw = "Final policy:\n1. Compare alternatives.\nExample:\n```\nPrefers short answers.\n```"
        for options, expected in (({}, "```\nPrefers short answers.\n```"),
                                  ({"reflection_policy_parser": PAPER_POLICY_PARSER}, "```\n\n```")):
            lm = load_frozen_lm(config | options)
            with self.subTest(options=options), patch.object(lm, "_generate", return_value=raw):
                self.assertEqual(lm("Reflect."), expected)

    def test_long_inputs_fail_without_silent_truncation(self):
        backend = self.reward()
        backend.max_length = 4
        with self.assertRaisesRegex(ValueError, "No response or context was truncated"):
            backend.score("brief", "question", "chosen", "rejected")
        lm = FrozenLM(str(self.base), device="cpu", max_input_tokens=1,
                      summary_max_new_tokens=2, reflection_max_new_tokens=3)
        with self.assertRaisesRegex(ValueError, "no text was truncated"):
            lm.summarize([{"role": "user", "content": "history"}], "policy")
        # An oversized reflection is skipped as an invalid proposal, never truncated.
        with patch.object(lm.model, "generate") as generate, patch("experiment.models.event") as log:
            self.assertEqual(lm("reflect on feedback"), "```\n\n```")
        generate.assert_not_called()
        skipped = [call.kwargs for call in log.call_args_list if call.args[0] == "reflection.parse"]
        self.assertEqual([(item["valid"], item["reason"]) for item in skipped], [(False, "input_too_long")])

    def test_capped_reflection_is_skipped_but_capped_summary_remains_usable(self):
        lm = FrozenLM(str(self.base), device="cpu", max_input_tokens=240,
                      summary_max_new_tokens=2, reflection_max_new_tokens=3)

        def capped(**kwargs):
            output = torch.full((1, kwargs["max_new_tokens"]), 8, dtype=torch.long)
            return torch.cat((kwargs["input_ids"], output), dim=1)

        with patch.object(lm.model, "generate", side_effect=capped), patch("experiment.models.event") as log:
            self.assertEqual(lm("reflect"), "```\n\n```")
            self.assertEqual(log.call_args.kwargs["reason"], "output_capped")
            reflection = next(call.kwargs for call in log.call_args_list
                              if call.args[0] == "generation" and "generated_tokens" in call.kwargs)
            self.assertEqual(reflection["generation_kind"], "reflection")
            self.assertEqual(reflection["generated_tokens"], 3)
            self.assertTrue(reflection["output_limit_reached"])
            self.assertTrue(reflection["output_capped"])
            self.assertFalse(reflection["ended_with_eos"])
            self.assertEqual(lm.summarize([{"role": "user", "content": "history"}], "summarize"), "brief brief")
            summary = log.call_args.kwargs
            self.assertEqual(summary["generation_kind"], "summary")
            self.assertEqual(summary["generated_tokens"], 2)
            self.assertTrue(summary["output_capped"])

    def test_generation_raises_typed_reflection_output_error_before_adapter_handling(self):
        lm = FrozenLM(str(self.base), device="cpu", max_input_tokens=240,
                      summary_max_new_tokens=2, reflection_max_new_tokens=3)

        def capped(**kwargs):
            return torch.cat((kwargs["input_ids"], torch.tensor([[8, 8, 8]])), dim=1)

        with patch.object(lm.model, "generate", side_effect=capped):
            with self.assertRaisesRegex(ReflectionOutputError, "3 tokens without EOS") as caught:
                lm._generate([{"role": "user", "content": "reflect"}], 3, reflection=True)
        self.assertEqual(caught.exception.reason, "output_capped")

    def test_empty_eos_reflection_is_skipped_and_execution_failures_propagate(self):
        lm = FrozenLM(str(self.base), device="cpu", max_input_tokens=240,
                      summary_max_new_tokens=2, reflection_max_new_tokens=3)

        def empty(**kwargs):
            return torch.cat((kwargs["input_ids"], torch.tensor([[2]])), dim=1)

        with patch.object(lm.model, "generate", side_effect=empty), patch("experiment.models.event") as log:
            self.assertEqual(lm("reflect"), "```\n\n```")
            self.assertEqual(log.call_args.kwargs["reason"], "empty")
        for error in (RuntimeError("CUDA execution failed"), ValueError("input budget exceeded")):
            with self.subTest(error=error), patch.object(lm, "_generate", side_effect=error):
                with self.assertRaises(type(error)) as caught:
                    lm("reflect")
                self.assertIs(caught.exception, error)

    def test_complete_policy_at_budget_is_usable_and_eos_status_remains_accurate(self):
        lm = FrozenLM(str(self.base), device="cpu", max_input_tokens=240,
                      summary_max_new_tokens=2, reflection_max_new_tokens=3)
        # A configured alternate EOS takes priority over the tokenizer's EOS.
        for configured_eos, final_token, accepted in [(2, 2, True), ([2, 9], 9, True),
                                                      ([9], 2, False), (None, 2, True)]:
            with self.subTest(configured_eos=configured_eos, final_token=final_token):
                lm.model.generation_config.eos_token_id = configured_eos

                def complete(**kwargs):
                    return torch.cat((kwargs["input_ids"], torch.tensor([[8, 8, final_token]])), dim=1)

                with patch.object(lm.model, "generate", side_effect=complete) as generate, \
                        patch.object(lm.tokenizer, "decode", return_value="Reasoning.\n```\nInfer supported preferences.\n```"), \
                        patch("experiment.models.event") as log:
                    self.assertEqual(lm("reflect"), "```\nInfer supported preferences.\n```")
                    self.assertEqual(generate.call_args.kwargs["eos_token_id"],
                                     configured_eos if configured_eos is not None else lm.tokenizer.eos_token_id)
                    completion = next(call.kwargs for call in log.call_args_list
                                      if call.args[0] == "generation" and "generated_tokens" in call.kwargs)
                    self.assertTrue(completion["output_limit_reached"])
                    self.assertEqual(completion["ended_with_eos"], accepted)
                    self.assertEqual(completion["output_capped"], not accepted)

    def test_real_tiny_model_reflection_reports_output_cap_before_empty_decode(self):
        lm = FrozenLM(str(self.base), device="cpu", max_input_tokens=240,
                      summary_max_new_tokens=2, reflection_max_new_tokens=1)
        # Equal logits deterministically select token 0 (padding), not EOS 2.
        # Actual HF generation reaches the cap even though decoding is empty.
        with torch.no_grad():
            for parameter in lm.model.parameters():
                parameter.zero_()
        with patch("experiment.models.event") as log:
            self.assertEqual(lm("reflect"), "```\n\n```")
            self.assertEqual(log.call_args.kwargs["reason"], "output_capped")
            completion = next(call.kwargs for call in log.call_args_list
                              if call.args[0] == "generation" and "generated_tokens" in call.kwargs)
            self.assertEqual(completion["generated_tokens"], 1)
            self.assertTrue(completion["output_capped"])


if __name__ == "__main__":
    unittest.main()
