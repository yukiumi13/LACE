from __future__ import annotations

import re
from typing import List, Optional, Sequence, Tuple

from lace.eval.grading import BatchGrader, OrderedListScore
from lace.utils.math_utils import extract_all_boxed_contents


def parse_gt_list(gt_raw) -> List[str]:
    import json
    if isinstance(gt_raw, list):
        return [str(g) for g in gt_raw]
    if isinstance(gt_raw, str):
        try:
            parsed = json.loads(gt_raw)
        except (json.JSONDecodeError, TypeError):
            return [gt_raw]
        return [str(g) for g in parsed] if isinstance(parsed, list) else [str(parsed)]
    return [str(gt_raw)]


def extract_solution_list(text: str) -> List[str]:
    if not isinstance(text, str):
        return []
    boxed = extract_all_boxed_contents(text)
    if boxed:
        return boxed
    match = re.search(r"<solution>(.*?)</solution>", text, re.DOTALL)
    if not match:
        return []
    content = match.group(1).strip()
    if not content:
        return []
    return [p.strip() for p in content.split(",")]


def extract_answers(text: str, n_gt: int) -> List[str]:
    parts = extract_solution_list(text)
    return parts[-n_gt:] if len(parts) > n_gt else parts


def claim_position(text: str, tokenizer, tag: str = "[[best]]") -> Optional[Tuple[int, int]]:
    pos = text.find(tag) if isinstance(text, str) else -1
    if pos == -1:
        return None
    cut = pos + len(tag)
    return len(tokenizer(text[:cut], add_special_tokens=False)["input_ids"]), cut


def first_claim(texts: Sequence[str], tokenizer, tag: str = "[[best]]") -> Tuple[Optional[int], Optional[int]]:
    claims = []
    for t, c in enumerate(texts):
        pos = claim_position(c, tokenizer, tag)
        if pos is not None:
            claims.append((pos[0], t, pos[1]))
    if not claims:
        return None, None
    _, idx, cut = min(claims)
    return idx, cut


def label_prob_winner(label_logprobs: Sequence[Optional[dict]], label: str = "best") -> Optional[int]:
    candidates = [(-lp[label], t) for t, lp in enumerate(label_logprobs) if lp is not None]
    return min(candidates)[1] if candidates else None


def best_or_pbest(score: float, individual_scores: Sequence[float],
                  best_idx: Optional[int], pbest_idx: Optional[int]) -> float:
    if best_idx is not None:
        return score
    if pbest_idx is not None:
        return individual_scores[pbest_idx]
    return 0.0


def plurality_class(classes: List[List[int]]) -> Optional[List[int]]:
    sizes = sorted((len(c) for c in classes), reverse=True)
    if not classes or (len(sizes) > 1 and sizes[0] == sizes[1]):
        return None
    return max(classes, key=len)


class QuestionScore:
    def __init__(self, grader: BatchGrader, individual_answers: List[List[str]],
                 final_answer: List[str], gt_list: List[str]):
        n_gt = len(gt_list)
        trim = lambda a: a[-n_gt:] if len(a) > n_gt else a
        self.answers = [trim(a) for a in individual_answers]
        self._final = OrderedListScore(grader, trim(final_answer), gt_list)
        self._individual = [OrderedListScore(grader, a, gt_list) if a else None for a in self.answers]
        self._grader = grader
        self._eq = {}
        answered = [j for j, a in enumerate(self.answers) if a]
        for jj, j in enumerate(answered):
            for i in answered[:jj]:
                a, b = self.answers[i], self.answers[j]
                if len(a) != len(b):
                    continue
                self._eq[(i, j)] = [grader.add(b[p], a[p]) for p in range(len(a))]

    def _same(self, i: int, j: int) -> bool:
        hs = self._eq.get((i, j))
        return hs is not None and all(self._grader[h] for h in hs)

    def resolve(self) -> dict:
        individual = [p.resolve() if p is not None else 0.0 for p in self._individual]
        k = len(individual)
        classes: List[List[int]] = []
        for j, a in enumerate(self.answers):
            if not a:
                continue
            for cls in classes:
                if self._same(cls[0], j):
                    cls.append(j)
                    break
            else:
                classes.append([j])
        win = plurality_class(classes)
        self.vote_idx = None if win is None else win[0]
        vote = 0.0 if win is None else individual[self.vote_idx]
        return {
            "score": self._final.resolve(),
            "individual_scores": individual,
            "mean_at_n": sum(individual) / k if k else 0.0,
            "pass_at_n": max(individual) if individual else 0.0,
            "voting_at_n": vote,
        }
