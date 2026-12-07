from __future__ import annotations

import re

from lace.eval.dart_verify import dart_available, dart_grade_batch
from lace.utils.math_utils import compute_math_verify, parse_ground_truth, parse_prediction
from lace.utils.logger import init_log

logger = init_log(__name__, level=20)

GRADER_MODES = ("math_verify", "dart", "dual", "hotpotqa_em")

_BOXED = re.compile(r"^\\boxed\{(.*)\}$", re.DOTALL)


def _strip_boxed(s: str) -> str:
    m = _BOXED.match(s.strip())
    return m.group(1) if m else s


def _norm_string(s: str) -> str:
    s = _strip_boxed(s).strip().strip("*").strip('"').strip("'").rstrip(".")
    return " ".join(s.casefold().split())


def _string_equal(pred: str, gt: str) -> bool:
    a, b = _norm_string(pred), _norm_string(gt)
    return bool(a) and a == b


class BatchGrader:
    def __init__(self, mode: str = "dual"):
        if mode not in GRADER_MODES:
            raise ValueError(f"grader mode must be one of {GRADER_MODES}, got {mode!r}")
        if mode in ("dart", "dual") and not dart_available():
            raise RuntimeError(
                f"grader mode '{mode}' requested but the dart venv is missing "
                "(looked in <repo>/.venv-dartmath, ~/.venv-dartmath; "
                "build it with scripts/setup_dartmath_venv.sh). Set grader=math_verify "
                "explicitly to grade without DART — results are then not comparable "
                "with dual-graded runs."
            )
        self.mode = mode
        self._pairs: list[tuple[str, str]] = []
        self._results: list[bool] | None = None

    def add(self, pred: str, gt: str) -> int:
        if self._results is not None:
            raise RuntimeError("BatchGrader already finalized")
        self._pairs.append((str(pred), str(gt)))
        return len(self._pairs) - 1

    def finalize(self) -> None:
        if self._results is not None:
            return
        n = len(self._pairs)
        if self.mode == "hotpotqa_em":
            from lace.eval.hotpotqa.grading import exact_match_score
            self._results = [exact_match_score(pred, gt) for pred, gt in self._pairs]
            return
        mv = [False] * n
        if self.mode in ("math_verify", "dual"):
            for i, (pred, gt) in enumerate(self._pairs):
                mv[i] = bool(compute_math_verify(parse_prediction(pred), parse_ground_truth(gt)))
        dart = [False] * n
        if self.mode in ("dart", "dual") and n > 0:
            items = [{"ref": _strip_boxed(gt), "pred": _strip_boxed(pred)} for pred, gt in self._pairs]
            verdicts = dart_grade_batch(items, on_error="none")
            if verdicts is None:
                verdicts = dart_grade_batch(items, on_error="none")
            if verdicts is None:
                logger.error(
                    f"dart worker failed twice on a batch of {n} pairs; grading this batch "
                    "with math_verify only and recording grader_mode='math_verify(dart_failed)'."
                )
                if self.mode == "dart":
                    for i, (pred, gt) in enumerate(self._pairs):
                        mv[i] = bool(compute_math_verify(parse_prediction(pred), parse_ground_truth(gt)))
                self.mode = "math_verify(dart_failed)"
            else:
                dart = verdicts
        self._results = [
            a or b or _string_equal(pred, gt)
            for (a, b, (pred, gt)) in zip(mv, dart, self._pairs)
        ]

    def __getitem__(self, handle: int) -> bool:
        if self._results is None:
            raise RuntimeError("call finalize() before reading results")
        return self._results[handle]

    def __len__(self) -> int:
        return len(self._pairs)


class OrderedListScore:
    def __init__(self, grader: BatchGrader, pred_items: list[str], gt_items: list[str]):
        self._n_gt = len(gt_items)
        limit = min(len(pred_items), len(gt_items))
        self._handles = [grader.add(pred_items[i], gt_items[i]) for i in range(limit)]
        self._grader = grader

    def resolve(self) -> float:
        if self._n_gt == 0 or not self._handles:
            return 0.0
        matches = sum(1 for h in self._handles if self._grader[h])
        return matches / self._n_gt
