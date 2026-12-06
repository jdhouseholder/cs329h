"""Reject unusable model outputs during search without hiding execution failures."""

from gepa import EvaluationBatch

from experiment.progress import event
from experiment.summary import SummaryOutputError


class SearchAdapter:
    """Give unusable summaries an objective-specific failure penalty.

    The underlying adapter stays strict for training and final evaluation. A
    failed candidate loses credit for the entire requested batch, including
    successful rows before the failure, so it cannot enter the Pareto frontier
    on the strength of a partial evaluation. These scores are selection penalties,
    not measured reward probabilities. The original seed must remain usable.
    """

    propose_new_texts = None

    def __init__(self, base, seed_instruction, *, allowed_example_ids=None, incoming_rollout=None):
        self.base = base
        self.seed_instruction = seed_instruction
        # GEPA's initial full evaluation scores the exact draw used for the RM update.
        self.incoming_rollout = incoming_rollout
        self.rejected_instructions = {}
        # A rollout search has a narrower data boundary than final evaluation.
        # Check it here, before any model call, so a future valset wiring change
        # cannot silently expose test rows (or another rollout) to GEPA.
        self.allowed_example_ids = (None if allowed_example_ids is None
                                    else frozenset(allowed_example_ids))
        if self.allowed_example_ids is not None:
            if not self.allowed_example_ids:
                raise ValueError("GEPA requires a nonempty current training rollout")
            self._check_row_ids(self.allowed_example_ids)

    def _check_row_ids(self, example_ids):
        if self.allowed_example_ids is None:
            return
        ids = set(example_ids)
        if ids - self.allowed_example_ids:
            raise ValueError("GEPA may score or reflect only on the current training rollout")
        if ids & self.base.eval_pair_ids:
            raise ValueError("GEPA prompt selection requires the current rollout's reward pairs")

    def reject_instruction(self, instruction, error, *, allow_seed=False):
        """Record an unusable candidate once, including pre-training failures."""
        if not isinstance(error, SummaryOutputError) or (instruction == self.seed_instruction and not allow_seed):
            raise error
        if instruction not in self.rejected_instructions:
            failure = {
                "error": str(error),
                "error_type": type(error).__name__,
                "failed_example_id": getattr(error, "example_id", None),
            }
            self.rejected_instructions[instruction] = failure
            event(
                "gepa.summary_rejection",
                "Rejected unusable candidate",
                instruction=instruction, **failure,
                rejected_instructions=len(self.rejected_instructions),
            )

    def evaluate(self, batch, candidate, capture_traces=False):
        self._check_row_ids(example.example_id for example in batch)
        instruction = self.base._instruction(candidate)
        if self.incoming_rollout is not None:
            rows, summaries = self.incoming_rollout
            if (instruction != self.seed_instruction or
                    [row.example_id for row in batch] != [row.example_id for row in rows]):
                raise ValueError("GEPA's initial evaluation must score the incoming instruction on the full rollout")
            self.incoming_rollout = None
            return self.base.evaluate(batch, candidate, capture_traces=capture_traces, rollout_summaries=summaries)
        if instruction not in self.rejected_instructions:
            try:
                return self.base.evaluate(batch, candidate, capture_traces=capture_traces)
            except SummaryOutputError as error:
                self.reject_instruction(instruction, error)

        failure = self.rejected_instructions[instruction]
        outputs, trajectories = [], [] if capture_traces else None
        for example in batch:
            output = {
                "example_id": example.example_id,
                "scored_pair": "eval" if example.example_id in self.base.eval_pair_ids else "reward",
                "summary": None,
                "chosen_reward": None,
                "rejected_reward": None,
                "margin": None,
                "accuracy": 0.0,
                "probability": 0.0,
                "log_probability": None,
                "search_objective": self.base.search_objective,
                "search_score": self.base.invalid_score,
                "invalid": True,
                "selection_penalty": True,
                **failure,
            }
            outputs.append(output)
            if trajectories is not None:
                pair = self.base.scoring_pair(example)
                trajectories.append({
                    "history": [dict(message) for message in example.history_messages],
                    "target_prompt": pair.prompt,
                    "chosen_response": pair.chosen,
                    "rejected_response": pair.rejected,
                    "output": dict(output),
                })
        return EvaluationBatch(outputs=outputs, scores=[self.base.invalid_score] * len(batch),
                               trajectories=trajectories)

    def make_reflective_dataset(self, candidate, eval_batch, components_to_update):
        if self.allowed_example_ids is not None and eval_batch.trajectories is not None:
            self._check_row_ids(trace["output"]["example_id"] for trace in eval_batch.trajectories)
            if any(trace["output"].get("scored_pair") != "reward" for trace in eval_batch.trajectories):
                raise ValueError("GEPA training-rollout reflection requires reward-pair feedback")
        return self.base.make_reflective_dataset(candidate, eval_batch, components_to_update)
