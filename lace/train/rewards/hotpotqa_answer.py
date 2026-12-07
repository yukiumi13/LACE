from __future__ import annotations

from typing import Any, List, Literal, Optional, Tuple

from pydantic import BaseModel

from lace.data.format_spec import BEST_TAG
from lace.eval.hotpotqa.grading import exact_match_score
from lace.eval.hotpotqa.protocol import answer_winner, thread_claim
from lace.eval.scoring import extract_answers


class HotpotQAAnswerRewardConfig(BaseModel):
    weight: float
    reduction: Literal["first_best", "mean"]
    answer_column: str = "answer"


def answer_turn(completion: Any) -> Tuple[str, int]:
    if not isinstance(completion, list):
        raise TypeError(f"HotPotQA reward expects conversational completions, got {type(completion).__name__}")
    assistant = [m for m in completion if m.get("role") == "assistant"]
    if not assistant:
        return "", 0
    return assistant[-1].get("content") or "", len(assistant) - 1


def _em(text: str, gt: str) -> float:
    ans = extract_answers(text, 1)
    return float(exact_match_score(ans[-1], gt)) if ans else 0.0


class HotpotQAAnswerReward:
    def __init__(self, config: HotpotQAAnswerRewardConfig, tokenizer=None, **kwargs):
        self.cfg = config
        self.weight = config.weight
        self.tokenizer = tokenizer
        if config.reduction == "first_best" and tokenizer is None:
            raise RuntimeError("first_best needs the tokenizer (prepare_rewards(..., tokenizer=...))")
        self.__name__ = f"hotpotqa_em_{config.reduction}"

    def group_reward(self, completions: List[Any], gt: str) -> float:
        turns = [answer_turn(c) for c in completions]
        if self.cfg.reduction == "mean":
            return sum(_em(text, gt) for text, _ in turns) / len(turns)
        claims: List[Optional[Tuple[int, int, int]]] = [
            thread_claim(text, rnd, self.tokenizer, BEST_TAG) for text, rnd in turns]
        win = answer_winner([None if c is None else (c[0], c[1]) for c in claims])
        if win is None:
            return 0.0
        return _em(turns[win][0][: claims[win][2]], gt)

    def __call__(self, completions, num_threads, **kwargs) -> List[float]:
        answers = kwargs[self.cfg.answer_column]
        out = []
        for g in range(0, len(completions), num_threads):
            gts = set(answers[g:g + num_threads])
            if len(gts) != 1:
                raise ValueError(f"group starting at row {g} mixes answers {sorted(gts)}")
            out.append(self.group_reward(completions[g:g + num_threads], answers[g]) * self.weight)
        return out
