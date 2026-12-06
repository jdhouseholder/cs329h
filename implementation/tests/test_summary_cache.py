"""Exercise restart reuse through real adapter/log plumbing without model calls."""

from contextlib import redirect_stdout
from copy import deepcopy
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from experiment.adapter import SummaryAdapter, _summary_identity
from experiment.generations import capture_generation, generation_context, generation_log
from experiment.summary_cache import generation_identity, is_gate, load_warmup_cache


CONFIG = {"summarizer": "model", "device": "cuda", "generation_backend": "vllm",
          "max_input_tokens": 1000, "summary_tokens": 256, "seed": 42,
          "rounds": 10, "method": "gepa", "summary_batch_size": 8}
PROVENANCE = {
    "torch": "runtime", "models": {"summarizer_revision": "pinned-revision"},
    "deterministic": True, "tf32": False, "cublas_workspace_config": ":4096:8",
    "generation": {"backend": "vllm", "versions": {"vllm": "worker-runtime"}},
    "experiment_source_sha256": {name: name + "-hash" for name in
                                 ("adapter.py", "generations.py", "models.py", "summary.py", "inference.py",
                                  "vllm_backend.py", "vllm_worker.py")},
}
INPUTS = {
    "models": {"summarizer": {"revision": "pinned-revision", "files_sha256": {
        "tokenizer.json": "tokenizer-hash", "model.safetensors": "weights-hash"}}},
    "runtime": {"python": [3, 12, 13], "packages": {"tokenizers": "1.0"}},
    "generation_runtime": {"python": [3, 12, 13], "packages": {"vllm": "1.0", "tokenizers": "1.0"}},
}


def example(history, identifier=None):
    return SimpleNamespace(example_id=identifier or history,
                           history_messages=[{"role": "user", "content": history}],
                           reward_pair=SimpleNamespace(prompt="target", chosen="chosen", rejected="rejected"))


class Summarizer:
    def __init__(self, summary_task_version="legacy"):
        self.calls = []
        self.summary_task_version = summary_task_version

    def summarize(self, messages, instruction):
        self.calls.append(messages)
        summary = "Prefers " + messages[-1]["content"]
        with capture_generation("summary", instruction=instruction) as record:
            record.update(valid=True, summary=summary, raw_output="##Summary " + summary)
        return summary


class BatchSummarizer(Summarizer):
    summary_batch_size = 8

    def summarize_batch(self, histories, instruction, *, contexts):
        results = []
        for history, context in zip(histories, contexts, strict=True):
            with generation_context(**context):
                results.append(self.summarize(history, instruction))
        return results


class SummaryCacheTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(redirect_stdout(io.StringIO()))
        self.rows = [example("brief answers", "uf-p-2/train/1"), example("detailed answers", "uf-p-2/train/2")]

    def run_dir(self, name, *, config=None, provenance=None, environment="pinned packages", inputs=INPUTS):
        path = self.root / name
        path.mkdir(parents=True)
        (path / "config.json").write_text(json.dumps(config or CONFIG))
        (path / "provenance.json").write_text(json.dumps(provenance or PROVENANCE))
        (path / "environment.freeze.txt").write_text(environment)
        (path / "split.json").write_text(json.dumps({"train_ids": [row.example_id for row in self.rows]}))
        if inputs is not None:
            (path / "execution-inputs.json").write_text(json.dumps(inputs))
        return path

    def generate(self, output, rows=None, *, cache=None, batch=False):
        config = json.loads((output / "config.json").read_text())
        lm = (BatchSummarizer if batch else Summarizer)(config.get("summary_task_version", "legacy"))
        reward = SimpleNamespace(score=Mock(return_value=(1, 0)))
        adapter = SummaryAdapter(lm, reward, summary_cache=cache)
        with generation_log(output), generation_context(phase="warmup"):
            values = list(adapter.summarize_examples(rows or self.rows, "policy"))
        return lm, adapter, values

    def load(self, output, rows=None, instruction="policy", *, roots=None, enabled=True):
        return load_warmup_cache(output, rows or self.rows, instruction,
                                 roots=roots or [self.root], enabled=enabled)

    def test_identical_restart_reuses_all_rows_across_rm_seeds_budgets_and_methods(self):
        source = self.run_dir("first")
        _, _, expected = self.generate(source)
        config = dict(CONFIG, seed=99, rounds=2, learning_rate=0.5, method="fixed")
        for batch in (False, True):
            with self.subTest(batch=batch):
                output = self.run_dir(f"restart-{batch}", config=config)
                # IDs and target pairs are irrelevant to frozen history summaries.
                rows = [example(row.history_messages[0]["content"], f"new-{i}")
                        for i, row in enumerate(self.rows)]
                cache = self.load(output, rows)
                lm, adapter, actual = self.generate(output, rows, cache=cache, batch=batch)
                self.assertEqual(actual, expected)
                self.assertEqual(lm.calls, [])
                report = json.loads((output / "summary-cache.json").read_text())
                self.assertEqual((report["reused_examples"], report["missing_examples"]), (2, 0))
                records = [json.loads(line) for line in (output / "generations.jsonl").read_text().splitlines()]
                self.assertTrue(all(row["kind"] == "summary_use" and row["cached"] for row in records))
                adapter.evaluate(rows, {"summary_instructions": "policy"})
                adapter.reward_model.score.return_value = (-1, 0)
                scores = adapter.evaluate(rows, {"summary_instructions": "policy"})
                self.assertEqual(adapter.reward_model.score.call_count, 4)
                self.assertEqual([row["accuracy"] for row in scores.outputs], [0, 0])

    def test_paper_protocol_reuses_seed_summaries_from_search_without_word_trimming(self):
        config = dict(CONFIG, protocol="plus-paper")
        source = self.run_dir("paper-source", config=config)
        rows = [example(" ".join(["preference"] * 60), self.rows[0].example_id)]
        with generation_log(source), generation_context(phase="search"):
            values = list(SummaryAdapter(Summarizer(), None).summarize_examples(rows, "policy"))
        output = self.run_dir("paper-restart", config=config)
        cache = self.load(output, rows)
        self.assertEqual(list(cache.values()), values)
        self.assertGreater(len(values[0].split()), 49)
        fixed = self.run_dir("legacy-restart")
        self.assertEqual(self.load(fixed, rows), {})

    def test_paper_cache_requires_training_rows_and_training_phases_in_donor(self):
        config = dict(CONFIG, protocol="plus-paper")
        source = self.run_dir("source", config=config)
        output = self.run_dir("paper-restart", config=config)
        training_row = self.rows[0]
        same_history = example("brief answers", "uf-p-2/test/1")
        # The same history/instruction key occurs under every record here.
        for phase, row in (("search", same_history), ("evaluation", training_row), ("test", same_history)):
            with generation_log(source), generation_context(phase=phase):
                list(SummaryAdapter(Summarizer(), None).summarize_examples([row], "policy"))
        self.assertEqual(self.load(output), {})
        with generation_log(source), generation_context(phase="rollout"):
            values = list(SummaryAdapter(Summarizer(), None).summarize_examples([training_row], "policy"))
        self.assertEqual(list(self.load(output).values()), values)
        (source / "split.json").unlink()
        self.assertEqual(self.load(output), {})

    def test_paper_cache_reexports_only_the_verified_training_draw(self):
        config = dict(CONFIG, protocol="plus-paper")
        source, relay, target = (self.run_dir(name, config=config) for name in ("source", "relay", "target"))
        self.generate(source, self.rows[:1])
        imported = self.load(relay, roots=[source])
        # Simulate a cached training use of some other, test-origin draw.
        # That draw has valid hashes for its inputs but no training provenance.
        other = _summary_identity(self.rows[1].history_messages, "policy")["summary_key"]
        self.generate(relay, cache={**imported, other: "From a test row"})
        self.assertEqual(self.load(target, roots=[relay]), imported)
        log = relay / "generations.jsonl"
        records = [json.loads(line) for line in log.read_text().splitlines()]
        self.assertTrue(all(row["kind"] == "summary_use" and row["cached"] for row in records))
        log.write_text("".join(json.dumps(dict(row, summary="different draw")) + "\n" for row in records))
        self.assertEqual(self.load(target, roots=[relay]), {})
        log.write_text("".join(json.dumps(row) + "\n" for row in records))
        manifest = relay / "summary-cache.json"
        legacy = json.loads(manifest.read_text())
        del legacy["training_imports_sha256"]
        manifest.write_text(json.dumps(legacy))
        self.assertEqual(self.load(target, roots=[relay]), {})

    def test_empty_plus_summary_survives_durable_cache_and_is_scored_as_text(self):
        config = dict(CONFIG, protocol="plus-paper")
        source = self.run_dir("empty-source", config=config)
        rows = self.rows[:1]
        lm = SimpleNamespace(summary_protocol="plus", summarize=Mock(return_value=""))
        with generation_log(source), generation_context(phase="search"):
            self.assertEqual(list(SummaryAdapter(lm, None).summarize_examples(rows, "policy")), [""])
        output = self.run_dir("empty-restart", config=config)
        cache = self.load(output, rows)
        self.assertEqual(list(cache.values()), [""])
        lm.summarize.reset_mock()
        reward = SimpleNamespace(score=Mock(return_value=(1, 0)))
        adapter = SummaryAdapter(lm, reward, summary_cache=cache)
        result = adapter.evaluate(rows, {"summary_instructions": "policy"})
        lm.summarize.assert_not_called()
        self.assertEqual(result.outputs[0]["summary"], "")
        self.assertEqual(reward.score.call_args.args[0], "")

    def test_fixed_task_cache_reuses_same_prompt_but_never_legacy_outputs(self):
        legacy_config = dict(CONFIG, protocol="plus-paper")
        fixed_config = dict(legacy_config, summary_task_version="fixed-v1")
        legacy = self.run_dir("legacy-source", config=legacy_config)
        self.generate(legacy)
        fixed = self.run_dir("fixed-source", config=fixed_config)
        self.assertEqual(self.load(fixed, roots=[legacy]), {})
        _, _, expected = self.generate(fixed, batch=True)

        restarted = self.run_dir("fixed-restart", config=fixed_config)
        cache = self.load(restarted, roots=[fixed])
        lm, _, actual = self.generate(restarted, cache=cache)
        self.assertEqual(actual, expected)
        self.assertEqual(lm.calls, [])

        legacy_restart = self.run_dir("legacy-restart", config=legacy_config)
        self.assertEqual(self.load(legacy_restart, roots=[fixed]), {})
        longer = self.run_dir("100-word-restart", config=fixed_config | {"summary_task_version": "fixed-100-v1"})
        self.assertEqual(self.load(longer, roots=[fixed]), {})
        history = self.rows[0].history_messages
        self.assertNotEqual(_summary_identity(history, "policy", "fixed-v1")["summary_key"],
                            _summary_identity(history, "policy", "fixed-100-v1")["summary_key"])

    def test_fixed_task_text_is_part_of_generation_and_summary_identity(self):
        from experiment import summary

        config = dict(CONFIG, protocol="plus-paper", summary_task_version="fixed-v1")
        history = self.rows[0].history_messages
        original_generation = generation_identity(config, PROVENANCE, "environment", INPUTS)
        original_summary = _summary_identity(history, "policy", summary_task_version="fixed-v1")
        legacy_summary = _summary_identity(history, "policy")
        self.assertNotEqual(original_summary["summary_key"], legacy_summary["summary_key"])

        # Keep provenance constant: this must respond to the literal template,
        # not merely rely on a source-file hash or a manually bumped version.
        with patch.object(summary, "PLUS_SUMMARY_TASK", summary.PLUS_SUMMARY_TASK + "\nOnly summarize preferences."):
            changed_generation = generation_identity(config, PROVENANCE, "environment", INPUTS)
            changed_summary = _summary_identity(history, "policy", summary_task_version="fixed-v1")
            self.assertNotEqual(changed_generation, original_generation)
            self.assertNotEqual(changed_summary["summary_key"], original_summary["summary_key"])
            self.assertEqual(_summary_identity(history, "policy"), legacy_summary)

    def test_partial_run_preserves_completed_batch_and_generates_only_missing_rows(self):
        source = self.run_dir("interrupted")
        self.generate(source, self.rows[:1], batch=True)
        invalid = dict(schema_version=1, kind="summary", phase="warmup", valid=False,
                       instruction="policy", summary="bad output",
                       **_summary_identity(self.rows[1].history_messages, "policy"))
        with (source / "generations.jsonl").open("a") as handle:
            handle.write(json.dumps(invalid) + "\n")
            handle.write('{"kind": "summary", "partial":')
        output = self.run_dir("restart")
        cache = self.load(output)
        lm, _, values = self.generate(output, cache=cache, batch=True)
        self.assertEqual(lm.calls, [self.rows[1].history_messages])
        self.assertEqual(values, ["Prefers brief answers", "Prefers detailed answers"])
        # A later replay can use summary_use records without the original source.
        replay = self.run_dir("replay")
        cache = self.load(replay, roots=[output])
        lm, _, actual = self.generate(replay, cache=cache)
        self.assertEqual(actual, values)
        self.assertEqual(lm.calls, [])

    def test_record_cut_inside_multibyte_character_does_not_block_reuse(self):
        source = self.run_dir("killed")
        _, _, expected = self.generate(source)
        record = json.dumps({"kind": "summary", "summary": "Prefers concise — direct answers"},
                            ensure_ascii=False).encode()
        with (source / "generations.jsonl").open("ab") as handle:
            handle.write(record[:record.index("—".encode()) + 1])  # Kill mid-character.
        output = self.run_dir("restart")
        cache = self.load(output)
        lm, _, actual = self.generate(output, cache=cache)
        self.assertEqual(actual, expected)
        self.assertEqual(lm.calls, [])

    def test_missing_log_target_does_not_block_another_source_or_new_generation(self):
        missing = self.run_dir("moved")
        (missing / "generations.jsonl").symlink_to(missing / "former-target")
        source = self.run_dir("source")
        self.generate(source, self.rows[:1])
        output = self.run_dir("fresh")
        cache = self.load(output)
        lm, _, _ = self.generate(output, cache=cache)
        self.assertEqual(lm.calls, [self.rows[1].history_messages])

    def test_actual_assets_and_installed_packages_invalidate_with_the_same_freeze_and_revision(self):
        config = dict(CONFIG, protocol="plus-paper", summary_temperature=1)
        source = self.run_dir("source", config=config)
        self.generate(source)
        for field in ("tokenizer.json", "model.safetensors", "runtime", "generation_runtime"):
            with self.subTest(field=field):
                inputs = deepcopy(INPUTS)
                if field.endswith((".json", ".safetensors")):
                    inputs["models"]["summarizer"]["files_sha256"][field] = "changed"
                else:
                    inputs[field]["packages"]["tokenizers"] = "2.0"
                output = self.run_dir(field, config=config, inputs=inputs)
                self.assertEqual(self.load(output, roots=[source]), {})
        for index, inputs in enumerate((None, {}, INPUTS | {"generation_runtime": None})):
            with self.subTest(incomplete=index):
                output = self.run_dir(f"incomplete-{index}", config=config, inputs=inputs)
                self.assertEqual(self.load(output, roots=[source]), {})
        inputs = deepcopy(INPUTS)
        inputs["models"]["reward"] = {"files_sha256": {"model.safetensors": "different RM"}}
        inputs["rollout_sha256"] = "different rollout"
        compatible = self.run_dir("compatible", config=config, inputs=inputs)
        self.assertEqual(len(self.load(compatible, roots=[source])), len(self.rows))

    def test_old_cached_use_needs_verified_origin_and_record_must_match_history(self):
        source = self.run_dir("legacy")
        self.generate(source)
        log = source / "generations.jsonl"
        records = [json.loads(line) for line in log.read_text().splitlines()]
        uses = [rec for rec in records if rec["kind"] == "summary_use"]
        (source / "summary-cache.json").write_text(json.dumps({"identity": {"version": 3}}))
        uses[0].update(cached=True, summary="unverified inherited text")
        log.write_text("".join(json.dumps(rec) + "\n" for rec in uses))
        output = self.run_dir("restart")
        self.assertEqual(self.load(output, roots=[source]), {uses[1]["summary_key"]: uses[1]["summary"]})
        uses[1]["history_sha256"] = uses[0]["history_sha256"]
        log.write_text("".join(json.dumps(rec) + "\n" for rec in uses))
        self.assertEqual(self.load(output, roots=[source]), {})

    def test_changed_prompt_or_history_is_a_cache_miss_and_duplicates_reuse(self):
        self.generate(self.run_dir("source"))
        output = self.run_dir("restart")
        self.assertEqual(self.load(output, instruction="different policy"), {})
        rows = [self.rows[0], example("changed history"), example("brief answers", "duplicate")]
        cache = self.load(output, rows)
        report = json.loads((output / "summary-cache.json").read_text())
        self.assertEqual((len(cache), report["reused_examples"], report["missing_examples"]), (1, 2, 1))

    def test_model_runtime_engine_budget_and_summary_source_changes_invalidate(self):
        self.generate(self.run_dir("source"))
        mutations = [
            ("config", "summarizer", "other-model"),
            ("config", "generation_backend", "transformers"),
            ("config", "summary_tokens", 512),
            ("config", "max_input_tokens", 2000),
            ("config", "summary_batch_size", 4),
            ("config", "vllm_max_num_seqs", 4),
            ("config", "vllm_max_num_batched_tokens", 16384),
            ("config", "device", "cpu"),
            ("models", "summarizer_revision", "other-revision"),
            ("models", "summarizer_revision", None),
            ("experiment_source_sha256", "summary.py", "new-contract"),
            ("experiment_source_sha256", "inference.py", "new-seeding-implementation"),
            ("experiment_source_sha256", "inference.py", None),
            ("experiment_source_sha256", "vllm_worker.py", "new-worker"),
            ("generation", "versions", {"vllm": "new-runtime"}),
        ]
        for index, (group, key, value) in enumerate(mutations):
            with self.subTest(group=group, key=key):
                config, provenance = deepcopy(CONFIG), deepcopy(PROVENANCE)
                (config if group == "config" else provenance[group])[key] = value
                output = self.run_dir(f"changed-{index}", config=config, provenance=provenance)
                self.assertEqual(self.load(output), {})
        output = self.run_dir("new-env", environment="changed tokenizer packages")
        self.assertEqual(self.load(output), {})

    def test_sampled_warmup_cache_rejects_greedy_and_other_seeds(self):
        greedy = self.run_dir("greedy")
        self.generate(greedy)
        config = dict(CONFIG, summary_temperature=1.0, summary_top_p=1.0, summary_top_k=-1, seed=42)
        sampled = self.run_dir("sampled", config=config)
        self.assertEqual(self.load(sampled, roots=[greedy]), {})
        self.generate(sampled)
        restarted = self.run_dir("sampled-restart", config=config)
        self.assertEqual(len(self.load(restarted, roots=[sampled])), len(self.rows))
        for index, change in enumerate(({"seed": 43}, {"summary_top_p": 0.9}, {"summary_top_k": 20})):
            changed = self.run_dir(f"sampled-changed-{index}", config=config | change)
            self.assertEqual(self.load(changed, roots=[sampled]), {})

    def test_disabled_cache_and_legacy_gates_generate_fresh(self):
        self.generate(self.run_dir("source"))
        gate = self.run_dir("gate-fixed-a")
        measurement = self.run_dir("fixed-42")
        (self.root / "plan.json").write_text(json.dumps({"runs": [
            {"stage": "repeatability", "config": {"output": str(gate)}},
            {"stage": "measurement", "config": {"output": str(measurement)}},
        ]}))
        self.assertTrue(is_gate(gate))
        self.assertFalse(is_gate(measurement))
        self.assertEqual(self.load(gate, enabled=False), {})
        lm, _, _ = self.generate(gate)
        self.assertEqual(len(lm.calls), 2)


if __name__ == "__main__":
    unittest.main()
