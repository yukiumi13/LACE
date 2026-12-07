from __future__ import annotations

import re
import string
from collections import Counter

_TEXT_WRAPPER = re.compile(r"\\(?:text|textbf|textit|mathrm)\s*\{([^{}]*)\}")


def strip_latex_text(s: str) -> str:
    prev = None
    while prev != s:
        prev, s = s, _TEXT_WRAPPER.sub(r"\1", s)
    return s


def normalize_answer(s: str) -> str:
    def remove_articles(text):
        return re.sub(r"\b(a|an|the)\b", " ", text)

    def white_space_fix(text):
        return " ".join(text.split())

    def remove_punc(text):
        exclude = set(string.punctuation)
        return "".join(ch for ch in text if ch not in exclude)

    return white_space_fix(remove_articles(remove_punc(s.lower())))


def exact_match_score(prediction: str, ground_truth: str) -> bool:
    return normalize_answer(strip_latex_text(prediction)) == normalize_answer(ground_truth)


def f1_score(prediction: str, ground_truth: str) -> float:
    pred = normalize_answer(strip_latex_text(prediction))
    gt = normalize_answer(ground_truth)
    if pred in ("yes", "no", "noanswer") and pred != gt:
        return 0.0
    if gt in ("yes", "no", "noanswer") and pred != gt:
        return 0.0
    pred_tokens, gt_tokens = pred.split(), gt.split()
    num_same = sum((Counter(pred_tokens) & Counter(gt_tokens)).values())
    if num_same == 0:
        return 0.0
    precision = num_same / len(pred_tokens)
    recall = num_same / len(gt_tokens)
    return 2 * precision * recall / (precision + recall)
