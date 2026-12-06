"""Check replay of freshly generated and handed-off summaries in a final round."""

import importlib.util
import json
from collections import deque
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from transformers import AutoTokenizer

from experiment.adapter import _summary_identity
from experiment.inference import prompt_seed, summary_sampling
from experiment.reflection import LEGACY_POLICY_PARSER, PAPER_POLICY_PARSER
from experiment.scoring import PLUS_REWARD_ARITHMETIC, pair_preference_scores
from experiment.summary import build_plus_summary_messages, decode_plus_summary
from test_models import write_tiny_model


SCRIPT = Path(__file__).resolve().parents[1] / "scripts/check-paper-runs.py"
SPEC = importlib.util.spec_from_file_location("paper_trace", SCRIPT)
trace = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(trace)


class PaperTraceTests(unittest.TestCase):
    def test_gepa_perfect_bf16_parent_screen_consumes_calls_without_reflection(self):
        from gepa import optimize
        from experiment.adapter import SummaryAdapter
        from experiment.generations import generation_log
        from experiment.run import SearchLogger, search_summary
        from test_adapter import Summarizer, example

        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        # Initial full evaluation, a perfect parent screen, then an ordinary
        # parent/child screen and the accepted child's full evaluation.
        margins = iter((100, 100, 0, 1, 1))
        adapter = SummaryAdapter(Summarizer(), SimpleNamespace(score=lambda *_: (next(margins), 0)),
                                 reward_arithmetic=PLUS_REWARD_ARITHMETIC)
        rows = [example(identifier="one")]
        logger = SearchLogger(root / "gepa.log")
        with generation_log(root):
            result = optimize(
                seed_candidate={"summary_instructions": "seed"}, trainset=rows, valset=rows, adapter=adapter,
                reflection_lm=lambda _: "```\nchallenger\n```", reflection_minibatch_size=1,
                perfect_score=adapter.perfect_score, max_metric_calls=5, raise_on_exception=True,
                write_agent_state=True, run_dir=str(root / "gepa-round-0"), logger=logger,
            )
        search = search_summary(result, logger, "seed")
        self.assertEqual((search["proposal_attempts"], search["selected_candidate"], result.total_metric_calls),
                         (1, 0, 5))
        (root / "search-0.json").write_text(json.dumps(search))
        (root / "summary-rejections-0.json").write_text("{}")
        log = list(trace.records(root / "generations.jsonl"))
        scores = [(r["instruction_sha256"], r["example_id"], r["search_score"]) for r in log if r["kind"] == "evaluation"]
        feedback = [(trace.sha(r["instruction"]), r["example_ids"]) for r in log if r["kind"] == "reflection_feedback"]
        def verify():
            trace.verify_selection(root, [{"rm_summary_instruction": "seed", "search": search, "metric_calls": 5}],
                                   [["one"]], ["seed", "seed"], [deque(scores)], [feedback],
                                   [[trace.sha("challenger")]], 5, 1)
        verify()
        # A nonperfect skipped screen has no supported explanation.
        scores[1] = (*scores[1][:2], -0.1)
        with self.assertRaises(AssertionError):
            verify()

    def test_reflection_audit_uses_the_saved_parser(self):
        raw = "Final policy:\nUse these steps:\n```\nexample\n```"
        old, legacy, revised = trace.parsed_policies(raw, False, LEGACY_POLICY_PARSER)
        self.assertIsNotNone(old)
        self.assertEqual(legacy, old)
        self.assertIsNone(revised)
        current, _, _ = trace.parsed_policies(raw, False, PAPER_POLICY_PARSER)
        self.assertIsNone(current)

    def test_no_cache_requires_one_fresh_draw_per_row_and_the_exact_rollout_handoff(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        model = root / "base"
        write_tiny_model(model)
        tokenizer = AutoTokenizer.from_pretrained(model)
        config = dict(summary_task_version="fixed-v1", summary_memoization=False,
                      summary_extraction="plus_full_sequence", seed=42, summary_temperature=1.0,
                      summary_tokens=2, reward_arithmetic=PLUS_REWARD_ARITHMETIC,
                      reflection_minibatch_size=3, max_metric_calls=2)
        policy = "Extract preferences."
        common_history = [{"role": "user", "content": "A shared history"}]
        rows = {i: SimpleNamespace(history_messages=common_history) for i in ("train1", "train2", "test1")}
        for name in ("seed-instruction.txt", "instruction-0.txt", "reflection-template.txt", "reflection-system.txt"):
            (root / name).write_text(policy + "\n")
        (root / "execution-inputs.json").write_text(json.dumps({"models": {"summarizer": {"path": str(model)}}}))
        (root / "summary-cache.json").write_text(json.dumps({"sources": []}))
        ident = _summary_identity(common_history, policy, "fixed-v1")
        prompt = tokenizer.apply_chat_template(build_plus_summary_messages(common_history, policy, "fixed-v1"),
                                               tokenize=True, add_generation_prompt=True)
        stream = []
        def record(kind, phase, row, **fields):
            stream.append(dict(kind=kind, phase=phase, round=0, example_id=row, **ident, **fields))

        def generate(row, phase, token):
            completion = [token, tokenizer.eos_token_id]
            summary = decode_plus_summary(tokenizer, prompt, completion, max_new_tokens=2,
                                          eos_token_id=tokenizer.eos_token_id)
            record("summary", phase, row, instruction=policy, valid=True, input_tokens=len(prompt),
                   generated_tokens=2, completion_token_ids=completion, summary=summary,
                   sampling=dict(summary_sampling(config), seed=prompt_seed(42, prompt)))
            return summary

        scores = pair_preference_scores(.5, .25, "log_probability", PLUS_REWARD_ARITHMETIC)
        def evaluation(row, phase, summary, pair):
            record("evaluation", phase, row, summary=summary, chosen_reward=.5, rejected_reward=.25,
                   margin=.25, scored_pair=pair, **scores)

        train = ["train1", "train2"]
        # Identical prompt keys produce separate logged row draws.
        summaries = [generate(row, "rollout", token) for row, token in zip(train, [4, 5], strict=True)]
        for row, summary in zip(train, summaries, strict=True):
            record("summary_use", "rollout", row, cached=False, summary=summary)
        for row, summary in zip(train, summaries, strict=True):
            record("summary_use", "search", row, cached=False, source="rollout", summary=summary)
            evaluation(row, "search", summary, "reward")
        summary = generate("test1", "evaluation", 6)
        record("summary_use", "evaluation", "test1", cached=False, summary=summary)
        evaluation("test1", "evaluation", summary, "eval")
        predictions = {"test1": {"summary": summary, **scores}}
        rounds = [{"metric_calls": 2}]
        def replay():
            (root / "generations.jsonl").write_text("".join(json.dumps(r) + "\n" for r in stream))
            return trace.verify_generations(root, config, rounds, [train], rows, predictions)
        with patch.object(trace, "verify_selection"):
            self.assertEqual(replay()["search_scores"], 2)
            stream[4]["summary"] = summaries[1]
            with self.assertRaises(AssertionError):
                replay()
            stream[4]["summary"] = summaries[0]
            stream[0]["completion_token_ids"][0] = 5
            with self.assertRaises(AssertionError):
                replay()


if __name__ == "__main__":
    unittest.main()
