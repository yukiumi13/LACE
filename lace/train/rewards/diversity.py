import numpy as np
from pydantic import BaseModel

from lace.data.format_spec import BEST_TAG, REASONING_TAGS, STOP_STRINGS, extract_reasoning, label_token
from lace.utils.logger import init_log

logger = init_log(__name__)

QUERY_PREFIX = ("Instruct: Retrieve the core reasoning logic and problem-solving strategy of the "
                "following solution.\nQuery: ")
JOIN_LABELS = (BEST_TAG, label_token("success"))

_FAIL_FAST_CALLS = 10
_MAX_CONSECUTIVE_FAILURES = 3


class DiversityRewardConfig(BaseModel):
    weight: float
    embedding_model: str = "Qwen/Qwen3-Embedding-0.6B"


def _closed(raw: str) -> bool:
    return extract_reasoning(raw, tags=list(REASONING_TAGS), min_chars=0) is not None


def _post_label_text(text: str) -> bool:
    cuts = [text.find(lbl) + len(lbl) for lbl in STOP_STRINGS if lbl in text]
    return bool(cuts) and bool(text[min(cuts):].strip())


class DiversityReward:
    def __init__(self, config: DiversityRewardConfig, device: str, tokenizer=None, **kwargs):
        from sentence_transformers import SentenceTransformer

        if tokenizer is None:
            raise ValueError("diversity needs the tokenizer (reasoning tags may be special tokens)")
        self.cfg = config
        self.tokenizer = tokenizer
        self.weight = config.weight
        self._calls = 0
        self._consecutive_failures = 0
        self.__name__ = "diversity"
        self.model = SentenceTransformer(config.embedding_model, device=device)

    def distance(self, texts: list) -> float:
        emb = self.model.encode([QUERY_PREFIX + t for t in texts])
        emb = emb / (np.linalg.norm(emb, axis=1, keepdims=True) + 1e-8)
        dist = np.clip(1.0 - emb @ emb.T, 0.0, 1.0)
        return float(dist[np.triu_indices(len(texts), k=1)].mean())

    def __call__(self, completions, num_threads, log_metric=None, completion_ids=None, **kwargs):
        if self.weight == 0.0:
            return [0.0] * (len(completions) // num_threads)

        if completions and isinstance(completions[0], list) and completions[0] and isinstance(completions[0][0], dict):
            completions = [item[0]["content"] for item in completions]
        if completion_ids is None or len(completion_ids) != len(completions):
            raise ValueError("checking reasoning closure needs trl's completion_ids")
        self._calls += 1
        raw = [self.tokenizer.decode(ids, skip_special_tokens=False) for ids in completion_ids]
        joins = [any(lbl in t for lbl in JOIN_LABELS) and _closed(r) for t, r in zip(completions, raw)]

        if log_metric is not None and completions:
            n = len(completions)
            log_metric("diversity/unclosed_frac", sum(not _closed(r) for r in raw) / n)
            log_metric("diversity/qualified_frac", sum(joins) / n)
            log_metric("diversity/post_label_text_frac", sum(map(_post_label_text, completions)) / n)

        try:
            rewards = []
            for i in range(0, len(completions), num_threads):
                group = [t for t, j in zip(completions[i:i + num_threads], joins[i:i + num_threads]) if j]
                rewards.append(self.distance(group) if len(group) >= 2 else 0.0)
        except Exception as e:
            self._consecutive_failures += 1
            if self._calls <= _FAIL_FAST_CALLS or self._consecutive_failures >= _MAX_CONSECUTIVE_FAILURES:
                raise RuntimeError(
                    f"diversity reward failed (call {self._calls}, {self._consecutive_failures} in a row); "
                    "treating as a bug, not a transient"
                ) from e
            logger.warning(f"Diversity calculation failed (call {self._calls}), group rewards zeroed: {e}")
            if log_metric is not None:
                log_metric("diversity/failed", 1.0)
            return [0.0] * (len(completions) // num_threads)
        self._consecutive_failures = 0
        if log_metric is not None:
            log_metric("diversity/failed", 0.0)
        return [r * self.weight for r in rewards]
