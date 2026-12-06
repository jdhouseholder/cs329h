"""Evaluate a frozen PLUS checkpoint/prompt on PersonalRewardBench's PRISM test users.

The outer Hugging Face split selects users; each row's ``split`` selects that
user's context or targets. Only inner ``train`` rows enter summaries. No prompt
search, user validation, or weight updates are performed.
"""

import argparse
from collections import defaultdict
import gc
import json
import os
from pathlib import Path
import time

from experiment.data import Pair, load_examples
from experiment.generations import generation_context
from experiment.inference import settings as inference_settings
from experiment.progress import event, monitor_run
from experiment.provenance import atomic_json, file_digest, json_digest
from experiment.scoring import LEGACY_REWARD_ARITHMETIC, pair_preference_scores


ROOT = Path(__file__).resolve().parents[1]
RELEASES = {
    "prism": ("MichaelR207/prism_personalized_0125",
              "a03cab5122c397f1307ed092423a05732cc2aa93"),
}
COLUMNS = ["conversation_id", "user_id", "context", "chosen", "rejected", "split"]


def read_json(path):
    return json.loads(Path(path).read_text())


def messages(value):
    """PRISM calls assistant turns 'model'; preserve their complete contents."""
    result = []
    for message in value:
        role = "assistant" if message["role"] == "model" else message["role"]
        if role not in {"user", "assistant"} or not isinstance(message["content"], str):
            raise ValueError("Expected user/assistant/model messages with text content")
        result.append({"role": role, "content": message["content"]})
    if not result:
        raise ValueError("Empty conversation")
    return result


def prompt_text(context):
    # PLUS merges the first user query into the summary-conditioning user turn.
    return context[0]["content"] + "".join(
        f"\n\n{message['role'].capitalize()}: {message['content']}" for message in context[1:]
    )


def pair_key(row):
    return Pair(prompt_text(row["context"]), row["chosen"], row["rejected"]).key


def group_users(rows, dataset):
    """Use shipped assignments and row order, retaining duplicate target rows."""
    users = {}
    conversations = {}
    for index, row in enumerate(rows):
        split = row["split"]
        if split not in {"train", "val", "test"}:
            raise ValueError(f"Unknown inner split: {split}")
        user = str(row["user_id"])
        conversation = str(row["conversation_id"])
        key = (user, conversation)
        if conversations.setdefault(key, split) != split:
            raise ValueError(f"Conversation crosses context/target splits: {key}")
        context = messages(row["context"])
        if context[0]["role"] != "user" or context[-1]["role"] != "user":
            raise ValueError("A preference context must start and end with a user turn")
        responses = [messages([row[side]])[0] for side in ("chosen", "rejected")]
        if any(response["role"] != "assistant" for response in responses):
            raise ValueError("Preference responses must be assistant/model turns")
        target = {"example_id": f"{dataset}/test/{index}", "user_id": user,
                  "conversation_id": conversation, "context": context,
                  "chosen": responses[0]["content"], "rejected": responses[1]["content"]}
        users.setdefault(user, {"train": [], "val": [], "test": []})[split].append(target)
    if not users:
        raise ValueError(f"Empty benchmark: {dataset}")
    for user, splits in users.items():
        if not splits["train"] or not splits["test"]:
            raise ValueError(f"Missing training context or targets: {dataset}/{user}")
        targets = {pair_key(row) for row in splits["test"]}
        if targets & {pair_key(row) for row in splits["train"]}:
            raise ValueError(f"Target preference appears in its own summary history: {dataset}/{user}")
    return users


def load_release(dataset, *, offline):
    from huggingface_hub import hf_hub_download
    import pyarrow.parquet as pq

    repo, revision = RELEASES[dataset]
    cache = Path(os.environ.get("HF_HOME", ROOT / ".cache/huggingface")) / "hub"
    path = Path(hf_hub_download(repo, "data/test-00000-of-00001.parquet", repo_type="dataset",
                                revision=revision, cache_dir=cache, local_files_only=offline))
    users = group_users(pq.read_table(path, columns=COLUMNS).to_pylist(), dataset)
    return users, {"repository": repo, "revision": revision, "outer_split": "test",
                   "parquet_sha256": file_digest(path), "users": len(users),
                   "inner_rows": {split: sum(len(u[split]) for u in users.values())
                                  for split in ("train", "val", "test")}}


def render_history(rows, dataset, prefix):
    sections = []
    for index, row in enumerate(rows, 1):
        prompt = prompt_text(row["context"])
        if dataset == "prism":
            sections.append(f"##Past conversation {index}##\n\n###Prompt###\n{prompt}\n\n"
                            f"###Chosen response###\n{row['chosen']}\n\n"
                            f"###Rejected response###\n{row['rejected']}")
        else:
            sections.append(f"The prompt was: `{prompt}`\n\nI chose this response: `{row['chosen']}`\n\n"
                            f"I rejected this response: `{row['rejected']}`")
    return [{"role": "user", "content": prefix + "\n\n".join(sections)}]


def conditioned_messages(summary, context, response):
    """Apply PLUS conditioning without reparsing role words inside user text."""
    result = [dict(message) for message in context]
    result[0]["content"] = (
        "Here is the summary of my preferences based on previous conversations: "
        f"{summary.strip()} In the following conversation, keep this in mind to personalize your response.\n\n"
        + result[0]["content"]
    )
    return result + [{"role": "assistant", "content": response}]


def score_target(reward, summary, row):
    """Reuse the trained scalar head and exact tokenizer settings; never truncate."""
    import torch

    texts = [reward.tokenizer.apply_chat_template(
        conditioned_messages(summary, row["context"], row[side]),
        tokenize=False, add_generation_prompt=False,
    ) for side in ("chosen", "rejected")]
    tokens = reward.tokenizer(texts, padding=True, truncation=False,
                              add_special_tokens=True, return_tensors="pt")
    limit = min(reward.max_length, reward.model.config.max_position_embeddings)
    if tokens["input_ids"].shape[1] > limit:
        raise ValueError(f"Reward input exceeds {limit} tokens: {row['example_id']}; no target was truncated")
    tokens = {key: value.to(reward.device) for key, value in tokens.items()
              if key in {"input_ids", "attention_mask"}}
    with torch.no_grad():
        return tuple(reward._rewards(tokens).cpu().tolist())


def source_run(run):
    config = read_json(run / "config.json")
    metrics = read_json(run / "metrics.json")
    if (read_json(run / "status.json").get("state") != "complete"
            or config.get("protocol") != "plus-paper"
            or config.get("method") not in {"gepa", "fixed"}
            or len(metrics["rounds"]) != config["rounds"]):
        raise ValueError("Expected a completed plus-paper run with a final prompt and reward checkpoint")
    instruction = (run / "selected-instruction.txt").read_text().strip()
    if not instruction or instruction != (run / f"instruction-{config['rounds'] - 1}.txt").read_text().strip():
        raise ValueError("Selected prompt differs from the final-round prompt")
    split = read_json(run / "split.json")
    from experiment.test_scores import checkpoint_artifacts, selection_metadata

    selection_metadata(config, split, metrics)
    train_path = ROOT / "data/upstream/data" / config["dataset"] / "train.jsonl"
    if file_digest(train_path) != split["train_source_sha256"]:
        raise ValueError("Source training data changed since the checkpoint was trained")
    examples = load_examples(train_path, config["dataset"])
    marker = "##Past conversation " if config["dataset"] == "prism" else "The prompt was: `"
    prefix = examples[0].history.split(marker, 1)[0]
    identity = {"run": str(run), "source_dataset": config["dataset"],
                "files_sha256": {name: file_digest(run / name) for name in (
                    "config.json", "metrics.json", "split.json", "selected-instruction.txt")},
                "checkpoint_artifacts_sha256": checkpoint_artifacts(run / "reward-model"),
                "reward_parameter_sha256": metrics["rounds"][-1]["rm_train"]["parameter_sha256"]}
    return config, instruction, prefix, examples, identity


def overlap_report(users, examples):
    # Count exact normalized preference pairs, independent of preferred ordering.
    # Include the complete source training pool, including histories and feedback.
    source_pairs = set()
    source_users = {str(example.user_id) for example in examples if example.user_id is not None}
    for example in examples:
        source_pairs.update(pair.key for pair in (*example.history_pairs, example.reward_pair, example.train_pair))
    matches = [row["example_id"] for splits in users.values() for row in splits["test"]
               if pair_key(row) in source_pairs]
    return {"target_pairs_in_source_training_pool": matches,
            "matching_source_user_ids": sorted(set(users) & source_users),
            "comparison": "whitespace-normalized prompt and unordered responses; source history/reward/train pairs"}


def check_lengths(config, instruction, bundles, histories, run):
    """Tokenize on CPU; expand the input allowance to retain complete histories."""
    from transformers import AutoTokenizer
    from experiment.models import local_model_path
    from experiment.summary import build_plus_summary_messages

    path = local_model_path(config["summarizer"])
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    model_limit = read_json(path / "config.json")["max_position_embeddings"]
    input_limit = model_limit - config["summary_tokens"]
    lengths = {dataset: {user: len(tokenizer.apply_chat_template(
        build_plus_summary_messages(history, instruction, config.get("summary_task_version", "legacy")),
        tokenize=True, add_generation_prompt=True,
    )) for user, history in users.items()} for dataset, users in histories.items()}
    largest = max(length for users in lengths.values() for length in users.values())
    config = dict(config, max_input_tokens=min(input_limit, max(config["max_input_tokens"], largest)))
    reward_tokenizer = AutoTokenizer.from_pretrained(run / "reward-model", local_files_only=True)
    reward_limit = min(config["max_reward_tokens"],
                       read_json(run / "reward-model/config.json")["max_position_embeddings"])
    target_lengths = {}
    for dataset, users in bundles.items():
        target_lengths[dataset] = {}
        for splits in users.values():
            for row in splits["test"]:
                texts = [reward_tokenizer.apply_chat_template(
                    conditioned_messages("", row["context"], row[side]),
                    tokenize=False, add_generation_prompt=False,
                ) for side in ("chosen", "rejected")]
                target_lengths[dataset][row["example_id"]] = max(
                    len(ids) for ids in reward_tokenizer(texts, add_special_tokens=True)["input_ids"]
                )
    return config, {
        "summary_input_tokens": lengths, "max_summary_input_tokens": largest,
        "summary_model_context": model_limit, "effective_max_input_tokens": config["max_input_tokens"],
        "histories_over_model_context": [f"{dataset}/{user}" for dataset, users in lengths.items()
                                         for user, length in users.items() if length > input_limit],
        "max_reward_tokens_without_summary": {d: max(v.values()) for d, v in target_lengths.items()},
        "reward_limit": reward_limit,
        "targets_over_reward_limit_without_summary": [key for users in target_lengths.values()
                                                       for key, length in users.items() if length > reward_limit],
        "reward_length_check": "empty summary at preparation; exact full input checked again at scoring",
        "history_truncation": False,
    }


def prepare(run, datasets, output, *, offline, device):
    config, instruction, prefix, examples, source = source_run(run)
    if device == "cpu" and config.get("generation_backend") == "vllm":
        raise ValueError("The saved vLLM summarizer requires CUDA for this evaluation")
    config = dict(config, summary_memoization=False)
    bundles, releases, overlap, histories = {}, {}, {}, {}
    for dataset in datasets:
        users, release = load_release(dataset, offline=offline)
        bundles[dataset], releases[dataset] = users, release
        overlap[dataset] = overlap_report(users, examples)
        histories[dataset] = {user: render_history(splits["train"], config["dataset"], prefix)
                              for user, splits in users.items()}
    config, lengths = check_lengths(config, instruction, bundles, histories, run)
    ready = not (lengths["histories_over_model_context"] or lengths["targets_over_reward_limit_without_summary"]
                 or any(report["target_pairs_in_source_training_pool"] for report in overlap.values()))
    plan = {"version": 1, "benchmark": "PersonalRewardBench", "source": source,
            "releases": releases, "context_split": "train", "unused_context_split": "val",
            "target_split": "test", "outer_split": "test", "device": device,
            "training": False, "prompt_search": False, "overlap": overlap,
            "effective_config": dict(config, device=device), "length_check": lengths,
            "ready_for_inference": ready,
            "summary_count": sum(len(users) for users in bundles.values()),
            "target_count": sum(r["inner_rows"]["test"] for r in releases.values()),
            "history_sha256": json_digest(histories),
            "code_sha256": {name: file_digest(ROOT / "experiment" / name) for name in (
                "personal_reward_bench.py", "models.py", "summary.py", "scoring.py", "test_scores.py",
                "inference.py", "vllm_backend.py", "vllm_worker.py")}}
    output.mkdir(parents=True, exist_ok=True)
    path = output / "plan.json"
    if path.exists() and read_json(path) != plan:
        raise ValueError(f"Inputs changed; use a new output directory: {output}")
    atomic_json(path, plan)
    return plan, config, instruction, bundles, histories


def prediction(summary, row, rewards, reward_arithmetic=LEGACY_REWARD_ARITHMETIC):
    chosen, rejected = rewards
    return {"example_id": row["example_id"], "user_id": row["user_id"],
            "conversation_id": row["conversation_id"], "summary": summary,
            "chosen_reward": chosen, "rejected_reward": rejected,
            "margin": chosen - rejected, **pair_preference_scores(chosen, rejected, "log_probability", reward_arithmetic)}


def report_predictions(predictions, seed):
    import numpy as np

    correct = sum(row["accuracy"] for row in predictions)
    total = len(predictions)
    accuracy = correct / total
    # Binomial draws equal resampling binary pair outcomes with replacement.
    draws = np.random.default_rng(seed).binomial(total, accuracy, size=10000) / total
    per_user = defaultdict(list)
    for row in predictions:
        per_user[row["user_id"]].append(row["accuracy"])
    return {"pairs": total, "users": len(per_user), "correct": int(correct), "accuracy": accuracy,
            "accuracy_ci95": np.quantile(draws, [0.025, 0.975]).tolist(),
            "ci_method": "pair bootstrap, 10000 resamples", "bootstrap_seed": seed,
            "macro_user_accuracy": float(np.mean([np.mean(v) for v in per_user.values()])),
            "ties": sum(row["margin"] == 0 for row in predictions), "ties_count_as": "incorrect"}


def verified_results(output, bundles, seed, source_run, reward_arithmetic=LEGACY_REWARD_ARITHMETIC):
    result = read_json(output / "results.json")
    summaries = read_json(output / "summaries.json")
    expected = {"benchmark": "PersonalRewardBench", "source_run": source_run, "training": False,
                "prompt_search": False, "context_split": "train"}
    if (any(result.get(key) != value for key, value in expected.items())
            or set(result["datasets"]) != set(bundles) or set(summaries) != set(bundles)):
        raise ValueError("Saved transfer results differ from the benchmark plan")
    for dataset, users in bundles.items():
        rows = [row for splits in users.values() for row in splits["test"]]
        saved = read_json(output / f"{dataset}-predictions.json")
        if len(saved) != len(rows) or set(summaries[dataset]) != set(users):
            raise ValueError(f"Saved transfer results have incomplete coverage: {dataset}")
        for item, row in zip(saved, rows, strict=True):
            summary = summaries[dataset][row["user_id"]]
            rewards = item["chosen_reward"], item["rejected_reward"]
            if (not isinstance(summary, str) or any(type(v) not in (int, float) for v in rewards)
                    or item != prediction(summary, row, rewards, reward_arithmetic)):
                raise ValueError(f"Saved transfer prediction differs: {row['example_id']}")
        if result["datasets"][dataset] != report_predictions(saved, seed):
            raise ValueError(f"Saved transfer metrics differ from predictions: {dataset}")
    return result


def evaluate(plan, config, instruction, bundles, histories, output):
    import torch
    from experiment.models import RewardModel
    from experiment.test_scores import CachedSummarizer, generation_runtime_identity

    if any(report["target_pairs_in_source_training_pool"] for report in plan["overlap"].values()):
        raise ValueError("Benchmark targets overlap source training; inspect plan.json and use a different source checkpoint")
    if not plan.get("ready_for_inference", True):
        raise ValueError("Input exceeds model context; inspect plan.json. No history or target is truncated")
    config = dict(config, device=plan["device"])
    arithmetic = config.get("reward_arithmetic", LEGACY_REWARD_ARITHMETIC)
    identity = {"plan_sha256": json_digest(plan),
                "generation_runtime": generation_runtime_identity(config, plan["device"])}
    provenance = output / "provenance.json"
    if provenance.exists() and read_json(provenance) != identity:
        raise ValueError("Runtime changed; use a new output directory")
    if (output / "results.json").exists():
        if not provenance.is_file():
            raise ValueError("Saved transfer results are missing their original provenance")
        return verified_results(output, bundles, config["seed"], plan["source"]["run"], arithmetic)
    atomic_json(provenance, identity)
    started = time.monotonic()
    torch.use_deterministic_algorithms(config.get("deterministic", True))
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = config.get("deterministic", True)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    cache = output / "summary-cache"
    summarizer = CachedSummarizer(config, cache, plan["device"])
    summaries = {}
    try:
        for dataset, users in histories.items():
            summaries[dataset] = {}
            user_ids = list(users)
            batch_size = inference_settings(config)["summary_batch_size"]
            for start in range(0, len(user_ids), batch_size):
                batch = user_ids[start:start + batch_size]
                with generation_context(phase="transfer_summary", dataset=dataset):
                    values = summarizer.summarize_batch(
                        [users[user] for user in batch], instruction,
                        contexts=[{"phase": "transfer_summary", "dataset": dataset, "user_id": user}
                                  for user in batch],
                    )
                if any(not isinstance(value, str) for value in values):
                    raise ValueError("Summary generation failed; see generations.jsonl")
                summaries[dataset].update(zip(batch, values, strict=True))
                event("transfer.summaries", "Generated user summaries", dataset=dataset,
                      completed=len(summaries[dataset]), total=len(users))
    finally:
        summarizer.close()
    del summarizer
    gc.collect()
    if plan["device"] == "cuda":
        torch.cuda.empty_cache()
    atomic_json(output / "summaries.json", summaries)
    # Release the summarizer before loading the reward model to minimize VRAM.
    reward = RewardModel(str(Path(plan["source"]["run"]) / "reward-model"),
                         device=plan["device"], max_length=config["max_reward_tokens"], init_value_head=False,
                         padding_side=config.get("reward_padding_side", "left"), reward_arithmetic=arithmetic)
    reward.model.requires_grad_(False)
    if reward.parameter_fingerprint() != plan["source"]["reward_parameter_sha256"]:
        raise ValueError("Reloaded reward weights differ from the saved final checkpoint")
    results = {}
    for dataset, users in bundles.items():
        predictions = []
        for user, splits in users.items():
            summary = summaries[dataset][user]
            for row in splits["test"]:
                predictions.append(prediction(summary, row, score_target(reward, summary, row), arithmetic))
            event("transfer.score", "Scored target preferences", dataset=dataset,
                  completed=len(predictions), total=plan["releases"][dataset]["inner_rows"]["test"])
        atomic_json(output / f"{dataset}-predictions.json", predictions)
        results[dataset] = report_predictions(predictions, config["seed"])
    result = {"benchmark": "PersonalRewardBench", "source_run": plan["source"]["run"],
              "training": False, "prompt_search": False, "context_split": "train",
              "elapsed_seconds": time.monotonic() - started, "datasets": results}
    atomic_json(output / "results.json", result)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path, help="Completed PLUS run containing the final RM and prompt")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--datasets", nargs="+", choices=tuple(RELEASES), default=list(RELEASES))
    parser.add_argument("--prepare-only", action="store_true", help="Inspect data and checkpoint files; load no model weights")
    parser.add_argument("--offline", action="store_true", help="Require the pinned datasets to be cached")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args(argv)
    run, output = args.run.expanduser().resolve(), args.output.expanduser().resolve()
    if output == run or run in output.parents:
        parser.error("Evaluation output must be separate from the source training run")
    plan, config, instruction, bundles, histories = prepare(
        run, sorted(set(args.datasets)), output, offline=args.offline, device=args.device,
    )
    print(json.dumps({"plan": str(output / "plan.json"), "summaries": plan["summary_count"],
                      "target_pairs": plan["target_count"], "ready_for_inference": plan["ready_for_inference"],
                      "max_input_tokens": config["max_input_tokens"], "overlap": plan["overlap"]}, indent=2))
    if not args.prepare_only:
        with monitor_run(output):
            result = evaluate(plan, config, instruction, bundles, histories, output)
            print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
