from __future__ import annotations

import re
from typing import Optional, Sequence


REASONING_TAGS: tuple[str, ...] = ("exploration", "think")

SUMMARY_TAG = "summary"

SA_LABELS: tuple[str, ...] = ("best", "success", "fail")


def label_token(label: str) -> str:
    return f"[[{label}]]"


BEST_TAG = label_token("best")

STOP_STRINGS: list[str] = [label_token(label) for label in SA_LABELS]

_LABEL_RE = re.compile("|".join(re.escape(label_token(label)) for label in SA_LABELS), re.IGNORECASE)


def extract_reasoning(
    text: str,
    tags: Sequence[str] = REASONING_TAGS,
    min_chars: int = 1,
    allow_unclosed: bool = False,
) -> Optional[str]:
    for tag in tags:
        match = re.search(f"<{tag}>(.*?)</{tag}>", text, re.DOTALL)
        if match and len(match.group(1).strip()) >= min_chars:
            return match.group(1).strip()
        if allow_unclosed:
            match = re.search(f"<{tag}>(.*)", text, re.DOTALL)
            if match and len(match.group(1).strip()) >= min_chars:
                return match.group(1).strip()
    return None
