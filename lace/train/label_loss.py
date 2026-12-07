from __future__ import annotations

import torch
import torch.nn.functional as F

from lace.data.format_spec import SA_LABELS, label_token


def label_tag_token_ids(tokenizer) -> dict[str, list[int]]:
    tags: dict[str, list[int]] = {}
    for label in SA_LABELS:
        tag = label_token(label)
        ids = tokenizer.encode(tag, add_special_tokens=False)
        if not ids:
            raise ValueError(f"tokenizer produced no ids for label tag {tag!r}")
        tags[tag] = list(ids)
    return tags


def label_weight_mask(
    labels: torch.Tensor, tag_id_seqs: list[list[int]], weight: float
) -> torch.Tensor:
    w = torch.ones(labels.shape, dtype=torch.float32, device=labels.device)
    seq_len = labels.shape[1]
    for ids in tag_id_seqs:
        n = len(ids)
        if n == 0 or seq_len < n:
            continue
        span = seq_len - n + 1
        match = torch.ones((labels.shape[0], span), dtype=torch.bool, device=labels.device)
        for k, token_id in enumerate(ids):
            match &= labels[:, k : k + span] == token_id
        if not bool(match.any()):
            continue
        for k in range(n):
            w[:, k : k + span][match] = weight
    return w


class WeightedLabelTokenLoss:
    GUARD_CALLS = 8

    def __init__(self, tag_id_seqs: list[list[int]], weight: float):
        self.tag_id_seqs = [list(ids) for ids in tag_id_seqs]
        self.weight = float(weight)
        self._calls = 0
        self._matched_rows = 0

    def __call__(self, outputs, labels, num_items_in_batch=None) -> torch.Tensor:
        if labels is None:
            raise ValueError(
                "WeightedLabelTokenLoss got labels=None — the batch must carry `labels` "
                "(completion_only_loss collator). Cannot weight what is not there."
            )
        shift_logits = outputs.logits[..., :-1, :]
        shift_labels = labels[..., 1:]

        weights = label_weight_mask(shift_labels, self.tag_id_seqs, self.weight)

        if self._calls < self.GUARD_CALLS:
            self._calls += 1
            self._matched_rows += int((weights != 1.0).any(dim=1).sum().item())
            if self._calls == self.GUARD_CALLS and self._matched_rows == 0:
                raise ValueError(
                    f"label_token_weight is a silent no-op: 0 label-tag matches in the "
                    f"first {self.GUARD_CALLS} batches. Most likely the tags tokenize "
                    "differently in context than standalone (BPE: '\\n[[best]]' matches, "
                    "' [[best]]' merges into 'Ġ[[' and does not) — check the dataset's "
                    "completion format against lace.data.format_spec.STOP_STRINGS."
                )

        per_token = F.cross_entropy(
            shift_logits.reshape(-1, shift_logits.size(-1)).float(),
            shift_labels.reshape(-1),
            ignore_index=-100,
            reduction="none",
        ).view_as(shift_labels)

        total = (per_token * weights).sum()
        if num_items_in_batch is not None:
            denom = num_items_in_batch
            if torch.is_tensor(denom):
                denom = denom.to(total.device)
            return total / denom
        return total / (shift_labels != -100).sum().clamp(min=1)
