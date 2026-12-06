"""GEPA prompt search against one fixed PLUS reward-model checkpoint."""

import hashlib
import json
import math

from gepa import EvaluationBatch
from experiment.progress import event
from experiment.generations import generation_context, record_generation
from experiment.summary import SummaryOutputError, render_plus_instruction, summary_word_limit
from experiment.scoring import (
    DEFAULT_SEARCH_OBJECTIVE, LEGACY_REWARD_ARITHMETIC, LOG_PROBABILITY_FLOOR, REWARD_ARITHMETIC,
    SEARCH_OBJECTIVES, pair_preference_scores,
)


SUMMARY_REFLECTION_TEMPLATE = """Task context: the assistant summarizes an individual user's response preferences
from that user's historical chosen/rejected response pairs. The instruction is shared
across users, whose preferences can differ. At deployment the assistant receives only
that user's history; the target pair, rewards, and correctness below are diagnostic
feedback for optimization.
The historical chosen/rejected responses are assistant alternatives judged by the
user, not text authored by the user. The feedback field `correct` means the reward
model ranked the preferred response above the dispreferred response; it does not
establish factual correctness or a preference shared by all users.
The application appends the fixed summary task requesting ##Summary and fewer than
50 words. That limit applies to the generated summary, not to your instructions.

Current shared preference-extraction instructions:
```
<curr_param>
```

Examples from different users, including their histories, generated summaries,
and diagnostic feedback:
```
<side_info>
```

Improve the procedure that extracts an individual user's response preferences
from their historical chosen/rejected response pairs.

The chosen and rejected texts are historical assistant responses. The user has
NOT chosen or rejected the generated preference summary. Reward-model feedback
measures how useful that summary was for predicting a later choice.

For each example, reason through:
1. What differs between the historical chosen and rejected responses?
2. Which differences plausibly explain the user's choice? Check the other
   historical pairs for supporting or conflicting evidence.
3. Does the generated summary preserve that preference distinction? Identify
   omissions and claims unsupported by the history.
4. What reusable extraction instruction could address the problem?

Illustrative example:
Two responses give the same correct answer. One is brief; the other adds a
worked explanation.
- A user who repeatedly chooses the brief response may favor direct answers
  over additional explanation.
- A user who repeatedly chooses the expanded response may favor worked
  explanations over brevity.
The extraction procedure should accommodate both outcomes. These are
illustrations, not preferences to assign to every user.

When several response traits differ at once, consider alternative explanations.
Preserve uncertainty when the history is ambiguous. Do not force different users
to have different summaries when their histories provide the same evidence.

Prioritize instructions for identifying preference tradeoffs over advice about
the summary's professional tone, layout, or polish. A useful summary explains
what this user's choices favor; generic praise such as "values clear, helpful
responses" may miss that signal.

Use diagnostic targets and rewards to assess the procedure. Every proposed
extraction step must work using only the supplied history. Examples in the final
instructions should illustrate the method, without turning their particular
preferences or topics into defaults.

Reason step by step about the observed successes and failures before revising the
instructions. You may change their length, structure, strategies, or examples.
Then write Final policy: and put the complete proposed instructions in a closed
triple-backtick block. Keep your analysis outside that final block."""

PLUS_REFLECTION_TEMPLATE = SUMMARY_REFLECTION_TEMPLATE.replace(
    "The application appends the fixed summary task requesting ##Summary and fewer than\n"
    "50 words. That limit applies to the generated summary, not to your instructions.",
    "The instructions must include the summary task requesting ##Summary and fewer than\n"
    "50 words. That limit applies to the generated summary, not to your instructions.",
)

FIXED_PLUS_REFLECTION_TEMPLATE = SUMMARY_REFLECTION_TEMPLATE


def fixed_reflection_template(summary_task_version):
    """Reflection meta-prompt for a fixed summary task, stating that task's word limit."""
    return FIXED_PLUS_REFLECTION_TEMPLATE.replace("50 words.", f"{summary_word_limit(summary_task_version)} words.")


def default_reflection_template(protocol, summary_task_version):
    if protocol != "plus-paper":
        return SUMMARY_REFLECTION_TEMPLATE
    if summary_task_version == "legacy":
        return PLUS_REFLECTION_TEMPLATE
    return fixed_reflection_template(summary_task_version)


def _summary_identity(messages, instruction, summary_task_version="legacy"):
    serialized = json.dumps([messages, render_plus_instruction(instruction, summary_task_version)],
                            sort_keys=True, ensure_ascii=False)
    history = json.dumps(messages, sort_keys=True, ensure_ascii=False)
    return {
        "summary_key": hashlib.sha256(serialized.encode()).hexdigest(),
        "history_sha256": hashlib.sha256(history.encode()).hexdigest(),
        "instruction_sha256": hashlib.sha256(instruction.encode()).hexdigest(),
    }


def reflection_record(trace):
    """Shared rendering input for GEPA and offline context-budget checks."""
    output = trace["output"]
    return {
        "Inputs": {"history": trace["history"]},
        "Generated Outputs": output["summary"],
        "Feedback": {
            "target_prompt": trace["target_prompt"],
            "preferred_response": trace["chosen_response"],
            "dispreferred_response": trace["rejected_response"],
            "chosen_reward": output["chosen_reward"],
            "rejected_reward": output["rejected_reward"],
            "reward_margin": output["margin"],
            "preference_probability": output["probability"],
            **{key: output[key] for key in ("log_probability", "search_objective", "search_score")
               if key in output},
            "correct": bool(output["accuracy"]),
            "guidance": (
                "Improve the summarizer's performance across users using these diagnostics. "
                "At deployment the summarizer receives that user's history, not the target pair or rewards."
            ),
        },
    }


class SummaryAdapter:
    """Generate summaries from history only; score target pairs separately.

    New runs generate a summary for each requested row. Historical replay can
    memoize draws by history and instruction. Every evaluation calls the RM.
    """

    # GEPA's proposer accesses this optional protocol attribute directly.
    propose_new_texts = None

    def __init__(self, summarizer, reward_model, use_summary=True, *, summary_cache=None,
                 search_objective=DEFAULT_SEARCH_OBJECTIVE, eval_pair_ids=(), memoize_summaries=True,
                 reward_arithmetic=LEGACY_REWARD_ARITHMETIC):
        if search_objective not in SEARCH_OBJECTIVES:
            raise ValueError(f"Unknown search objective: {search_objective}")
        self.summarizer = summarizer
        self.reward_model = reward_model
        self.use_summary = use_summary
        self.search_objective = search_objective
        if reward_arithmetic not in REWARD_ARITHMETIC:
            raise ValueError(f"Unknown reward arithmetic: {reward_arithmetic}")
        self.reward_arithmetic = reward_arithmetic
        self.eval_pair_ids = frozenset(eval_pair_ids)
        if not memoize_summaries and summary_cache:
            raise ValueError("Fresh summary generation cannot import a summary cache")
        self._summary_cache = dict(summary_cache or {}) if memoize_summaries else None

    def scoring_pair(self, example):
        """Use PLUS evaluation targets only for explicitly designated rows."""
        return example.eval_pair if example.example_id in self.eval_pair_ids else example.reward_pair

    @property
    def perfect_score(self):
        return 0.0 if self.search_objective == "log_probability" else 1.0

    @property
    def invalid_score(self):
        return LOG_PROBABILITY_FLOOR - 1.0 if self.search_objective == "log_probability" else 0.0

    @staticmethod
    def _instruction(candidate):
        if set(candidate) != {"summary_instructions"}:
            raise ValueError("Expected exactly one candidate component: summary_instructions")
        instruction = candidate["summary_instructions"]
        if not isinstance(instruction, str) or not instruction.strip():
            raise ValueError("Summary instructions must be a nonempty string")
        return instruction

    def _validate_instruction(self, candidate):
        # Candidate quality is decided by GEPA's scores, not lexical heuristics.
        return self._instruction(candidate)

    def _identity(self, messages, instruction):
        return _summary_identity(messages, instruction,
                                 getattr(self.summarizer, "summary_task_version", "legacy"))

    def _valid_summary(self, summary):
        # PLUS scores every extracted string, including empty text. The
        # development protocol still requires a nonempty normalized summary.
        return isinstance(summary, str) and (
            getattr(self.summarizer, "summary_protocol", "fixed") == "plus" or bool(summary.strip())
        )

    def summarize_example(self, example, instruction):
        self._validate_instruction({"summary_instructions": instruction})
        if not self.use_summary:
            return ""
        messages = [dict(message) for message in example.history_messages]
        identity = self._identity(messages, instruction)
        key = identity["summary_key"]
        with generation_context(example_id=example.example_id, **identity):
            cached = self._summary_cache is not None and key in self._summary_cache
            if not cached:
                try:
                    summary = self.summarizer.summarize(messages, instruction)
                    if not self._valid_summary(summary):
                        raise SummaryOutputError(f"Empty or invalid summary for {example.example_id}", raw_output=summary)
                except SummaryOutputError as error:
                    error.example_id = example.example_id
                    event("summaries.invalid", "Summary generation failed its output contract",
                          example_id=example.example_id, instruction=instruction,
                          raw_output=error.raw_output, error=str(error))
                    raise
                summary = summary.strip()
                if self._summary_cache is not None:
                    self._summary_cache[key] = summary
            else:
                event("summaries", "Using cached summary", example_id=example.example_id)
                summary = self._summary_cache[key]
            record_generation("summary_use", cached=cached, summary=summary)
        return summary

    def evaluate(self, batch, candidate, capture_traces=False, *, rollout_summaries=None):
        instruction = self._validate_instruction(candidate)
        outputs, scores, objective_scores = [], [], []
        trajectories = [] if capture_traces else None
        summaries = self.summarize_examples(batch, instruction) if rollout_summaries is None else rollout_summaries
        for index, (example, summary) in enumerate(zip(batch, summaries, strict=True)):
            if rollout_summaries is not None:
                identity = self._identity(example.history_messages, instruction)
                record_generation("summary_use", cached=False, source="rollout", summary=summary,
                                  example_id=example.example_id, **identity)
            event("evaluation", "Preparing pair", index=index + 1, total=len(batch), example_id=example.example_id)
            pair = self.scoring_pair(example)
            event("evaluation", "Scoring pair", index=index + 1, total=len(batch), example_id=example.example_id)
            chosen, rejected = self.reward_model.score(
                summary if self.use_summary else None, pair.prompt, pair.chosen, pair.rejected
            )
            chosen, rejected = float(chosen), float(rejected)
            margin = chosen - rejected
            if not all(math.isfinite(value) for value in (chosen, rejected, margin)):
                raise ValueError(f"Nonfinite reward for {example.example_id}")
            output = {
                "example_id": example.example_id,
                "scored_pair": "eval" if example.example_id in self.eval_pair_ids else "reward",
                "summary": summary,
                "chosen_reward": chosen,
                "rejected_reward": rejected,
                "margin": margin,
                **pair_preference_scores(chosen, rejected, self.search_objective, self.reward_arithmetic),
            }
            outputs.append(output)
            scores.append(output["search_score"])
            objective_scores.append({key: output[key] for key in ("probability", "accuracy", "log_probability")})
            identity = self._identity([dict(message) for message in example.history_messages], instruction)
            record_generation("evaluation", **output, **identity, use_summary=self.use_summary)
            event("evaluation", "Pair scored", index=index + 1, total=len(batch),
                  margin=round(margin, 6), correct=bool(output["accuracy"]))
            if trajectories is not None:
                trajectories.append({
                    "history": [dict(message) for message in example.history_messages],
                    "target_prompt": pair.prompt,
                    "chosen_response": pair.chosen,
                    "rejected_response": pair.rejected,
                    "output": dict(output),
                })
        return EvaluationBatch(outputs=outputs, scores=scores, trajectories=trajectories,
                               objective_scores=objective_scores)

    def summarize_examples(self, examples, instruction):
        """Batch cache misses while preserving example order and cache identity."""
        self._validate_instruction({"summary_instructions": instruction})
        generate_batch = getattr(self.summarizer, "summarize_batch", None)
        if not self.use_summary or generate_batch is None:
            for example in examples:
                yield self.summarize_example(example, instruction)
            return
        size = self.summarizer.summary_batch_size
        cursor = 0
        while cursor < len(examples):
            chunk = []
            identities, missing = [], {}
            values = self._summary_cache if self._summary_cache is not None else {}
            # Fill the submission queue with actual work. Cached/duplicate
            # histories must not consume its capacity or starve the scheduler.
            while cursor < len(examples) and len(missing) < size:
                example = examples[cursor]
                cursor += 1
                chunk.append(example)
                history = [dict(message) for message in example.history_messages]
                identity = self._identity(history, instruction)
                # Positions keep identical prompts separate for fresh generation.
                key = identity["summary_key"] if self._summary_cache is not None else cursor
                identities.append((identity, key))
                if key not in values and key not in missing:
                    missing[key] = (history, dict(example_id=example.example_id, **identity))
            failures = {}
            if missing:
                results = generate_batch([item[0] for item in missing.values()], instruction,
                                         contexts=[item[1] for item in missing.values()])
                if len(results) != len(missing):
                    raise RuntimeError("Summary backend returned the wrong batch length")
                for key, summary in zip(missing, results, strict=True):
                    if isinstance(summary, SummaryOutputError):
                        failures[key] = summary
                    elif not self._valid_summary(summary):
                        failures[key] = SummaryOutputError("Empty or invalid summary", raw_output=summary)
                    else:
                        values[key] = summary.strip()
            fresh = set(missing)
            for example, (identity, key) in zip(chunk, identities, strict=True):
                with generation_context(example_id=example.example_id, **identity):
                    if key in failures:
                        error = failures[key]
                        error.example_id = example.example_id
                        event("summaries.invalid", "Summary generation failed its output contract",
                              example_id=example.example_id, instruction=instruction,
                              raw_output=error.raw_output, error=str(error))
                        raise error
                    cached = key not in fresh
                    if cached:
                        event("summaries", "Using cached summary", example_id=example.example_id)
                    summary = values[key]
                    record_generation("summary_use", cached=cached, summary=summary)
                    fresh.discard(key)
                # Do not leak this row's logging context into reward scoring.
                yield summary

    def make_reflective_dataset(self, candidate, eval_batch, components_to_update):
        self._instruction(candidate)
        if components_to_update != ["summary_instructions"]:
            raise ValueError("Only summary_instructions can be optimized")
        if eval_batch.trajectories is None:
            raise ValueError("Reflection requires captured evaluation trajectories")
        records = []
        for trace in eval_batch.trajectories:
            records.append(reflection_record(trace))
        event("reflection.feedback", "Prepared training feedback", examples=len(records),
              example_ids=[trace["output"]["example_id"] for trace in eval_batch.trajectories])
        record_generation(
            "reflection_feedback", instruction=candidate["summary_instructions"],
            example_ids=[trace["output"]["example_id"] for trace in eval_batch.trajectories],
        )
        return {"summary_instructions": records}
