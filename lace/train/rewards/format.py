from typing import Literal

from pydantic import BaseModel

from lace.data.format_spec import BEST_TAG, label_token
from lace.train.rewards.correctness import CorrectnessReward, CorrectnessRewardConfig

SUCCESS_TAG, FAIL_TAG = label_token("success"), label_token("fail")
CONSISTENT, INCONSISTENT, NO_VERDICT = 1.0, 0.5, -1.0


def graded_single_best(n_best: int, num_threads: int) -> float:
    return 0.0 if n_best == 0 else 1.0 - (n_best - 1) / max(num_threads - 1, 1)


def verdict_score(has_success: bool, has_fail: bool, is_correct: bool) -> float:
    if not (has_success or has_fail):
        return NO_VERDICT
    consistent = (has_success and is_correct) or (has_fail and not is_correct)
    return CONSISTENT if consistent else INCONSISTENT


class FormatRewardConfig(BaseModel):
    weight: float
    mode: Literal["single_best", "verdict"]
    answer_column: str = "ground_truth"


class FormatReward:
    def __init__(self, config: FormatRewardConfig, **kwargs):
        self.cfg = config
        self.weight = config.weight
        self.__name__ = f"format/{config.mode}"
        if config.mode == "verdict":
            self._grader = CorrectnessReward(CorrectnessRewardConfig(
                weight=1.0, reduction="mean", answer_column=config.answer_column))

    def __call__(self, completions, completion_ids, num_threads, **kwargs):
        if completions and isinstance(completions[0], list) and completions[0] and isinstance(completions[0][0], dict):
            completions = [item[0]["content"] for item in completions]
        if self.cfg.mode == "verdict":
            references = kwargs[self.cfg.answer_column]
            self._grader.grade(list(completions), list(references))

        rewards = []
        for i in range(0, len(completions), num_threads):
            group = completions[i:i + num_threads]
            if self.cfg.mode == "single_best":
                rewards.append(graded_single_best(sum(BEST_TAG in c for c in group), len(group)))
                continue
            scores = []
            for comp, ref in zip(group, references[i:i + num_threads]):
                if BEST_TAG in comp:
                    continue
                has_success, has_fail = SUCCESS_TAG in comp, FAIL_TAG in comp
                is_correct = (has_success or has_fail) and self._grader.direct_verify_reward(comp, ref) == 1.0
                scores.append(verdict_score(has_success, has_fail, is_correct))
            rewards.append(sum(scores) / len(scores) if scores else 0.0)
        return [r * self.weight for r in rewards]
