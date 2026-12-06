"""Real GEPA, run-loop, and final-collection integration without model compute.

Only the LM/RM and expensive model-asset readiness are replaced. Released-row
parsing, selection, checkpoints, generation logs, and final collection are real.
Distinct target sentinels make accidental reward/train/eval routing observable.
"""

import argparse
from contextlib import redirect_stdout
from copy import deepcopy
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from experiment import final_runs
from experiment.generations import generation_context, capture_generation
from experiment.provenance import atomic_json, json_digest
from experiment.run import run
from test_data import pin_fixture_data


class ProtocolIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        (self.root / "environment.freeze.txt").write_text("protocol integration fixture\n")
        self.enterContext(redirect_stdout(io.StringIO()))
        # An inherited tracking configuration must never contact a service.
        self.enterContext(patch.dict("os.environ", {"CS329H_MLFLOW_ENABLED": "0"}))

    def released_data(self, dataset):
        directory = self.root / "data/upstream/data" / dataset
        directory.mkdir(parents=True)
        for split, count in (("train", 512), ("test", 3)):
            rows = []
            for index in range(count):
                # Duplicate histories have distinct labels and may cross rollout boundaries.
                history_id = f"history:{split}:{index // 2}"
                if dataset == "prism":
                    history = (f"##Past conversation 1##\n###Prompt###\n{history_id}\n"
                               "###Chosen response###\nold preferred\n###Rejected response###\nold rejected")
                else:
                    history = (f"The prompt was: `{history_id}`\n\nI chose this response: `old preferred`\n\n"
                               "I rejected this response: `old rejected`")
                row = {"id": index, "context_messages": [{"role": "user", "content": history +
                       "\n\nBased on this information, summarize my preferences. Start with ##Summary"}]}
                for prefix, role in (("", "reward"), ("train_", "rm"), ("eval_", "eval")):
                    row["reward_prompt" if not prefix else prefix + "prompt"] = f"{role}:{split}:{index}"
                    row[prefix + "chosen"] = f"{role.upper()}_CHOSEN_{split}_{index}"
                    row[prefix + "rejected"] = f"{role.upper()}_REJECTED_{split}_{index}"
                rows.append(row)
            (directory / f"{split}.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
        pin_fixture_data(self.root)

    def execute_and_collect(self, dataset, *, warm=False):
        output = self.root / dataset / ("warm" if warm else "cold")
        observation = {"updates": 0, "scores": [], "training": [], "reflections": [], "summaries": []}
        test = self

        class LM:
            model_revision = "fixture-snapshot"
            summary_protocol = "plus"
            summary_task_version = "fixed-prism-v1" if dataset == "prism" else "fixed-v1"
            summary_batch_size = 64
            backend_metadata = {"backend": "vllm", "versions": {"vllm": "fixture"}}

            def summarize(self, history, instruction):
                text = history[0]["content"]
                test.assertNotIn("CHOSEN_train", text)
                test.assertNotIn("CHOSEN_test", text)
                if "history:test:" in text:
                    test.assertEqual(observation["updates"], 2, "Test history reached a training decision")
                observation["summaries"].append((text, instruction))
                history_id = text.split("history:", 1)[1].split("\n", 1)[0].rstrip("`")
                summary = f"{instruction}\n{history_id}"
                with capture_generation("summary", instruction=instruction) as record:
                    record.update(valid=True, summary=summary)
                return summary

            def summarize_batch(self, histories, instruction, *, contexts):
                values = []
                for history, context in zip(histories, contexts, strict=True):
                    with generation_context(**context):
                        values.append(self.summarize(history, instruction))
                return values

            def __call__(self, prompt):
                test.assertIn("reward:train:", prompt)
                for forbidden in ("history:test:", "eval:", "rm:", "EVAL_CHOSEN", "RM_CHOSEN"):
                    test.assertNotIn(forbidden, prompt)
                observation["reflections"].append(prompt)
                return f"```\ncandidate {len(observation['reflections'])}\n```"

        class RM:
            global_optimizer_steps = 0

            def __init__(self, *args, **kwargs):
                if kwargs.get("init_value_head", True):
                    test.assertEqual(kwargs["padding_side"], "tokenizer_default")
                else:
                    self.global_optimizer_steps = int((Path(args[0]) / "model.safetensors").read_text())

            def configure_training(self, total_steps, *, schedule):
                test.assertEqual((total_steps, schedule), (2, "plus"))
                return {"total_optimizer_steps": total_steps, "schedule": schedule, "warmup_steps": 1,
                        "initial_lr": 9e-6, "min_lr": 0.1 * 9e-6}

            def score(self, summary, prompt, chosen, rejected):
                role, split, index = prompt.split(":")
                instruction, history_id = summary.splitlines()
                test.assertEqual(history_id, f"{split}:{int(index) // 2}")
                test.assertEqual(chosen, f"{role.upper()}_CHOSEN_{split}_{index}")
                test.assertEqual(rejected, f"{role.upper()}_REJECTED_{split}_{index}")
                observation["scores"].append((prompt, observation["updates"]))
                if split == "test":
                    test.assertEqual((role, observation["updates"]), ("eval", 2))
                    # Opposite to the training objective: test cannot choose prompts.
                    return -1.0, 0.0
                test.assertEqual(role, "reward")
                rank = int(instruction.split()[-1]) if instruction.startswith("candidate ") else 0
                return -1.0 + rank / 20 + max(0, observation["updates"] - 1) / 100, 0.0

            def train_pairs(self, pairs, *, epochs, batch_size, seed, shuffle):
                test.assertEqual((len(pairs), epochs, batch_size, shuffle), (256, 1, 256, False))
                for summary, prompt, chosen, rejected in pairs:
                    role, split, index = prompt.split(":")
                    test.assertEqual((role, split), ("rm", "train"))
                    test.assertEqual(summary.splitlines()[-1], f"{split}:{int(index) // 2}")
                    test.assertEqual(chosen, f"RM_CHOSEN_train_{index}")
                    test.assertEqual(rejected, f"RM_REJECTED_train_{index}")
                observation["training"].append(deepcopy(pairs))
                before = self.global_optimizer_steps
                self.global_optimizer_steps += 1
                observation["updates"] = self.global_optimizer_steps
                return {"optimizer_steps": 1, "examples": 256, "global_step_before": before,
                        "global_step_after": self.global_optimizer_steps,
                        "learning_rates_used": [0.0 if before == 0 else 9e-6],
                        "next_learning_rate": 9e-6 if before == 0 else 0.1 * 9e-6}

            def parameter_fingerprint(self):
                return json_digest(max(0, self.global_optimizer_steps - 1))

            def save(self, path):
                path.mkdir()
                (path / "config.json").write_text("{}")
                (path / "model.safetensors").write_text(str(self.global_optimizer_steps))

        def manifest(config, *, root, rollouts, dropped_ids):
            sources = {path.name: final_runs.digest(path)
                       for path in Path(final_runs.__file__).parent.glob("*.py")}
            runtime = {"python": [3, 12], "packages": {"vllm": "fixture"}}
            return {"schema_version": 1, "experiment_source_sha256": sources,
                    "models": {"summarizer": {"revision": LM.model_revision,
                                              "files_sha256": {"model.safetensors": "fixture-weights"}}},
                    "runtime": runtime, "generation_runtime": runtime,
                    "rollout_sha256": json_digest({
                        "rollout_ids": [[row.example_id for row in rows] for rows in rollouts],
                        "dropped_train_ids": dropped_ids})}

        args = argparse.Namespace(protocol="plus-paper", dataset=dataset, method="gepa", seed=42, split_seed=42,
                                  output=str(output), device="cuda", deterministic=True,
                                  summarizer="Qwen/Qwen2.5-3B-Instruct", reward_model="Qwen/Qwen2.5-0.5B-Instruct",
                                  summary_temperature=1.0, reflection_temperature=1.0,
                                  rm_scheduler="plus",
                                  generation_backend="vllm", summary_batch_size=64,
                                  summary_cache=True, prepare_only=False)
        with (
            patch("experiment.run.ROOT", self.root),
            patch("experiment.run.vendored_sources", return_value={}),
            patch("experiment.models.load_frozen_lm", return_value=LM()),
            patch("experiment.models.RewardModel", RM),
            patch("experiment.run.execution_manifest", manifest),
            patch("torch.cuda.is_available", return_value=True),
            patch("torch.cuda.get_device_name", return_value="fixture"),
            patch("torch.cuda.memory_allocated", return_value=0),
            patch("torch.cuda.memory_reserved", return_value=0),
        ):
            run(args)

        config = final_runs.read(output / "config.json")
        test.assertEqual((config["max_metric_calls"], config["rollout_batch_size"],
                          config["reflection_minibatch_size"]), (2090, 256, 3))
        inputs = final_runs.read(output / "execution-inputs.json")
        data = self.root / "data/upstream/data" / dataset
        spec = {"dataset": dataset, "config": config,
                "execution_inputs": inputs | {"data_sha256": {
                    f"{kind}.jsonl": final_runs.digest(data / f"{kind}.jsonl") for kind in ("train", "test")}},
                "attempts": [{"output": str(output)}],
                "plus_reference_accuracy_percent": final_runs.DATASETS[dataset][1]}
        with patch("experiment.models.RewardModel", RM):
            result = final_runs.collect_run(spec, root=self.root)
        return output, spec, result, observation

    def test_real_gepa_final_results_obey_pair_and_timing_boundaries_for_every_dataset(self):
        for dataset in final_runs.DATASETS:
            with self.subTest(dataset=dataset):
                self.released_data(dataset)
                output, spec, result, observation = self.execute_and_collect(dataset)
                self.assertEqual((result["examples"], result["correct"], result["rounds"]), (3, 0, 2))
                self.assertFalse((output / "recovery").exists())
                self.assertTrue((output / "reward-model/model.safetensors").is_file())
                self.assertEqual(result["selection_source"], "rollout")
                self.assertEqual(len(observation["reflections"]), 14)
                self.assertEqual([entry for entry in observation["scores"] if entry[0].startswith("eval:")],
                                 [(f"eval:test:{index}", 2) for index in range(3)])
                metrics = final_runs.read(output / "metrics.json")
                self.assertEqual(["evaluation" in row for row in metrics["rounds"]], [False, True])
                self.assertEqual([row["metric_calls"] for row in metrics["rounds"]], [2090, 2090])
                self.assertEqual((output / "instruction-0.txt").read_text().strip(), "candidate 7")
                self.assertEqual((output / "selected-instruction.txt").read_text().strip(), "candidate 14")
                self.assertEqual({pair[0].splitlines()[0] for pair in observation["training"][1]}, {"candidate 7"})
                self.assertEqual({pair[0].splitlines()[0] for pair in observation["training"][0]},
                                 {(output / "seed-instruction.txt").read_text().strip()})
                generations = [json.loads(line) for line in (output / "generations.jsonl").read_text().splitlines()]
                plan = final_runs.read(output / "rm-training.json")
                evaluations = [row for row in generations if row["kind"] == "evaluation"]
                for logged, (prompt, updates) in zip(evaluations, observation["scores"], strict=True):
                    _, split, index = prompt.split(":")
                    self.assertEqual(logged["example_id"], f"{dataset}/{split}/{int(index) + 1}")
                    if logged["phase"] == "search":
                        self.assertIn(logged["example_id"], plan["rollout_ids"][logged["round"]])
                        self.assertEqual(logged["scored_pair"], "reward")
                        self.assertEqual(updates, logged["round"])
                    else:
                        self.assertEqual((logged["phase"], logged["round"], updates), ("evaluation", 1, 2))
                for index, rollout_ids in enumerate(plan["rollout_ids"]):
                    self.assertEqual({row["example_id"] for row in evaluations
                                      if row["phase"] == "search" and row["round"] == index}, set(rollout_ids))
                original = deepcopy(metrics)
                metrics["rounds"][0]["evaluation"] = metrics["test"]
                atomic_json(output / "metrics.json", metrics)
                with self.assertRaisesRegex(ValueError, "final scoring after the last update"):
                    final_runs.collect_run(spec, root=self.root)
                atomic_json(output / "metrics.json", original)
                original["selection_source"] = "test"
                atomic_json(output / "metrics.json", original)
                with self.assertRaisesRegex(ValueError, "rollout-only selection"):
                    final_runs.collect_run(spec, root=self.root)

    def test_retry_regenerates_every_draw_and_hands_initial_rollout_to_gepa(self):
        dataset = "uf-p-2"
        self.released_data(dataset)
        cold, _, _, first = self.execute_and_collect(dataset)
        retry, _, _, second = self.execute_and_collect(dataset, warm=True)
        self.assertEqual(first, second)
        for output in (cold, retry):
            report = final_runs.read(output / "summary-cache.json")
            self.assertEqual((report["enabled"], report["reused_examples"], report["sources"]), (False, 0, []))
            log = [json.loads(line) for line in (output / "generations.jsonl").read_text().splitlines()]
            uses = [record for record in log if record["kind"] == "summary_use"]
            self.assertTrue(all(use["cached"] is False for use in uses))
            for index in range(2):
                draws = [(r["example_id"], r["summary"]) for r in uses if r["round"] == index
                         and r["phase"] == "rollout"]
                handoff = [(r["example_id"], r["summary"]) for r in uses if r["round"] == index
                           and r.get("source") == "rollout" and r["phase"] == "search"]
                self.assertEqual(len(draws), 256)
                self.assertEqual(handoff, draws)
            self.assertEqual(sum(r["kind"] == "summary" for r in log),
                             sum(r.get("source") != "rollout" for r in uses))
        for name in ("instruction-0.txt", "selected-instruction.txt", "test-predictions.json"):
            self.assertEqual((cold / name).read_bytes(), (retry / name).read_bytes())


if __name__ == "__main__":
    unittest.main()
