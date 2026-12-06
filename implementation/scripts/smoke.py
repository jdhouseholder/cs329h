"""Offline setup checks. Synthetic checks are not experimental measurements."""

import argparse
import math
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "plus"), str(ROOT / "gepa" / "src")]


def smoke_gepa():
    from gepa import EvaluationBatch, optimize

    class SyntheticAdapter:
        def __init__(self, preferred_instruction):
            self.preferred_instruction = preferred_instruction

        def evaluate(self, batch, candidate, capture_traces=False):
            margin = 2.0 if candidate["summary_instructions"] == self.preferred_instruction else -2.0
            outputs = [{"margin": margin, "accuracy": float(margin > 0)} for _ in batch]
            return EvaluationBatch(
                outputs=outputs,
                scores=[1.0 / (1.0 + math.exp(-margin)) for _ in batch],
                trajectories=outputs if capture_traces else None,
            )

        def make_reflective_dataset(self, candidate, eval_batch, components_to_update):
            assert eval_batch.trajectories is not None
            return {
                component: [
                    {"Inputs": "synthetic history", "Generated Outputs": candidate[component], "Feedback": trace}
                    for trace in eval_batch.trajectories
                ]
                for component in components_to_update
            }

        def propose_new_texts(self, candidate, reflective_dataset, components_to_update):
            assert reflective_dataset["summary_instructions"]
            return {component: self.preferred_instruction for component in components_to_update}

    candidate = {"summary_instructions": "initial instructions"}
    with tempfile.TemporaryDirectory(prefix="cs329h-gepa-") as directory:
        # A changed synthetic reward in round 1 must cause re-evaluation.
        # Only prompt text crosses round boundaries; GEPA state does not.
        for round_index, instruction in enumerate(("prefer brief responses", "prefer detailed responses")):
            result = optimize(
                seed_candidate=candidate,
                trainset=["synthetic training case"],
                valset=["synthetic validation case"],
                adapter=SyntheticAdapter(instruction),
                max_metric_calls=4,
                reflection_minibatch_size=1,
                run_dir=str(Path(directory) / f"round-{round_index}"),
                seed=42,
                raise_on_exception=True,
            )
            candidate = result.best_candidate
            assert candidate == {"summary_instructions": instruction}, candidate
    print("PASS: GEPA candidate evaluation, proposal, selection, and fresh search after a reward change.")


def smoke_plus(device):
    import torch
    from openrlhf.models import PairWiseLoss, get_llm_for_sequence_regression
    from transformers import Qwen2Config, Qwen2ForCausalLM

    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable to PyTorch.")
    torch.manual_seed(42)
    torch.set_num_threads(2)
    config = Qwen2Config(
        vocab_size=32,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        max_position_embeddings=128,
        bos_token_id=1,
        eos_token_id=2,
        pad_token_id=0,
    )
    with tempfile.TemporaryDirectory(prefix="cs329h-plus-") as directory:
        base = Path(directory) / "base"
        Qwen2ForCausalLM(config).save_pretrained(base)
        model = get_llm_for_sequence_regression(
            str(base), "reward", bf16=False, init_value_head=True, attn_implementation="sdpa"
        ).to(device)
        tokens = torch.tensor([[1, 4, 5, 2], [1, 8, 9, 2]], device=device)
        mask = torch.ones_like(tokens)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        before = model.score.weight.detach().clone()
        model.train()
        rewards = model(tokens, attention_mask=mask)
        loss = PairWiseLoss()(rewards[:1], rewards[1:])
        assert torch.isfinite(loss), loss
        loss.backward()
        assert model.score.weight.grad.abs().sum() > 0
        assert model.model.embed_tokens.weight.grad.abs().sum() > 0
        optimizer.step()
        assert not torch.equal(before, model.score.weight)

        model.eval()
        with torch.no_grad():
            rewards = model(tokens, attention_mask=mask)
            padding = torch.zeros((2, 2), device=device, dtype=tokens.dtype)
            padded_rewards = model(torch.cat((padding, tokens), 1), attention_mask=torch.cat((padding, mask), 1))
            torch.testing.assert_close(rewards, padded_rewards)

        checkpoint = Path(directory) / "reward-checkpoint"
        model.save_pretrained(checkpoint)
        restored = get_llm_for_sequence_regression(
            str(checkpoint), "reward", bf16=False, attn_implementation="sdpa"
        ).to(device).eval()
        with torch.no_grad():
            torch.testing.assert_close(rewards, restored(tokens, attention_mask=mask))

    print(f"PASS: PLUS reward model, backbone/head gradients, optimizer step, padding, checkpoint reload ({device}).")
    print(f"PyTorch {torch.__version__}; CUDA build {torch.version.cuda}; CUDA visible: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}; supported architectures: {torch.cuda.get_arch_list()}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gepa-only", action="store_true", help="Run dependency-free GEPA checks only.")
    parser.add_argument("--cuda", action="store_true", help="Run the tiny PLUS model on CUDA instead of CPU.")
    args = parser.parse_args()
    smoke_gepa()
    if not args.gepa_only:
        smoke_plus("cuda" if args.cuda else "cpu")
    print("Setup checks passed. No pretrained models, benchmark data, or API calls were used.")


if __name__ == "__main__":
    main()
