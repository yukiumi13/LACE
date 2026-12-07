from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Callable, Optional, Sequence

import torch

from lace.utils.logger import init_log

logger = init_log(__name__)

MAX_THREADS = 16


@dataclass(frozen=True)
class GroupLayout:
    num_threads: int
    num_generations: int = 1
    num_groups_per_batch: int = 1

    def __post_init__(self):
        if not (1 <= self.num_threads <= MAX_THREADS):
            raise ValueError(f"num_threads must be in [1, {MAX_THREADS}], got {self.num_threads}")
        if self.num_generations < 1:
            raise ValueError(f"num_generations must be >= 1, got {self.num_generations}")
        if self.num_groups_per_batch < 1:
            raise ValueError(f"num_groups_per_batch must be >= 1, got {self.num_groups_per_batch}")

    @property
    def rows_per_group(self) -> int:
        return self.num_threads


    def check_batch_rows(self, n_rows: int, what: str = "batch") -> None:
        if n_rows % self.num_threads != 0:
            raise ValueError(
                f"{what} has {n_rows} rows, not divisible by num_threads={self.num_threads}; "
                "group alignment is broken."
            )


@dataclass
class ThreadBatch:
    layout: GroupLayout
    tensors: dict[str, torch.Tensor] = field(default_factory=dict)

    def __post_init__(self):
        if not self.tensors:
            raise ValueError("ThreadBatch requires at least one tensor")
        rows = {name: t.shape[0] for name, t in self.tensors.items()}
        if len(set(rows.values())) != 1:
            raise ValueError(f"tensors disagree on row count: {rows}")
        self.layout.check_batch_rows(next(iter(rows.values())), "ThreadBatch")

    @property
    def num_rows(self) -> int:
        return next(iter(self.tensors.values())).shape[0]

    @property
    def num_groups(self) -> int:
        return self.num_rows // self.layout.num_threads

    def __getitem__(self, name: str) -> torch.Tensor:
        return self.tensors[name]

    def grouped(self, name: str) -> torch.Tensor:
        t = self.tensors[name]
        return t.view(self.num_groups, self.layout.num_threads, *t.shape[1:])


_PATH_MARKERS = re.compile(
    r"(You are Path \d+\.?"
    r"|<path_\d+>"
    r"|Path \d+ of \d+"
    r"|You are \d+-th out of \d+ parallel reasoning paths"
    r"|solution path \d+)"
)


def prompt_signature(prompt) -> Optional[str]:
    if prompt is None:
        return None
    if isinstance(prompt, str):
        return _PATH_MARKERS.sub("", prompt)
    if isinstance(prompt, (list, tuple)):
        parts = []
        for msg in prompt:
            content = msg.get("content", "") if isinstance(msg, dict) else str(msg)
            parts.append(_PATH_MARKERS.sub("", content))
        return "\x1e".join(parts)
    return None


def _default_signature(row: dict[str, Any]) -> Optional[str]:
    return prompt_signature(row.get("prompt"))


AGENT_GROUP_COLUMNS = ("env_id", "game_seed")


def make_column_signature(columns: Sequence[str]) -> Callable[[dict[str, Any]], str]:
    def sig(row: dict[str, Any]) -> str:
        return "\x1e".join(str(row[c]) for c in columns)

    return sig


def _validate_group_ids(dataset, num_threads: int, group_ids, what: str) -> None:
    cols = dataset.column_names
    has_tid, has_gid = "thread_idx" in cols, "group_id" in cols
    for g in group_ids:
        base = g * num_threads
        rows = [dataset[base + i] for i in range(num_threads)]
        if has_tid:
            tids = [int(r["thread_idx"]) for r in rows]
            if tids != list(range(num_threads)):
                raise ValueError(
                    f"{what}: rows {base}..{base + num_threads - 1} have thread_idx={tids}, "
                    f"expected {list(range(num_threads))}. Threads are permuted or shifted — "
                    "thread order is semantic (3D-RoPE thread axis / path prompts)."
                )
        if has_gid:
            gids = {r["group_id"] for r in rows}
            if len(gids) != 1:
                raise ValueError(
                    f"{what}: rows {base}..{base + num_threads - 1} span group_ids {sorted(map(str, gids))}; "
                    "group boundary is misaligned."
                )
            if base > 0 and dataset[base - 1]["group_id"] == rows[0]["group_id"]:
                raise ValueError(
                    f"{what}: row {base - 1} and row {base} share group_id "
                    f"{rows[0]['group_id']!r} across a group boundary — groups are larger "
                    f"than num_threads={num_threads} or the dataset was built with a "
                    "different thread count."
                )


def validate_grouped_dataset(
    dataset,
    num_threads: int,
    signature_fn: Optional[Callable[[dict[str, Any]], Optional[str]]] = None,
    max_groups: Optional[int] = 64,
    what: str = "dataset",
) -> None:
    n = len(dataset)
    if n % num_threads != 0:
        raise ValueError(
            f"{what}: {n} rows is not divisible by num_threads={num_threads}. "
            "The flat-rows format requires every group to be complete."
        )
    sig = signature_fn or _default_signature

    total_groups = n // num_threads
    if max_groups is None or total_groups <= max_groups:
        group_ids = range(total_groups)
    else:
        group_ids = [*range(max_groups - 1), total_groups - 1]

    cols = getattr(dataset, "column_names", None) or []
    if "group_id" in cols or "thread_idx" in cols:
        _validate_group_ids(dataset, num_threads, group_ids, what)
        logger.info(
            f"{what}: group structure OK via id columns "
            f"({len(list(group_ids))}/{total_groups} groups checked, num_threads={num_threads})"
        )
        return

    checked = 0
    for g in group_ids:
        base = g * num_threads
        sigs = [sig(dataset[base + i]) for i in range(num_threads)]
        if any(s is None for s in sigs):
            logger.warning(
                f"{what}: rows {base}..{base + num_threads - 1} have no derivable group "
                "signature; skipping structural validation. Validate before tokenization."
            )
            return
        if len(set(sigs)) != 1:
            bad = [base + i for i, s in enumerate(sigs) if s != sigs[0]]
            raise ValueError(
                f"{what}: rows {base}..{base + num_threads - 1} should be one group of "
                f"{num_threads} threads but have differing signatures (mismatch at rows {bad}). "
                "The dataset is shifted, shuffled, or built with a different num_threads."
            )
        checked += 1
    logger.info(f"{what}: group structure OK ({checked}/{total_groups} groups checked, num_threads={num_threads})")


MIN_PROMPT_AGREEMENT = 0.85


def check_prompt_group_alignment(
    input_ids, labels, num_threads: int, min_agreement: float = MIN_PROMPT_AGREEMENT
) -> None:
    if num_threads <= 1:
        return
    n_rows = input_ids.shape[0]
    if n_rows % num_threads != 0:
        raise ValueError(
            f"training batch has {n_rows} rows, not divisible by num_threads="
            f"{num_threads}; batches must cut on group boundaries."
        )
    prompt_len = (labels != -100).float().argmax(dim=-1)
    ids_g = input_ids.view(-1, num_threads, input_ids.shape[-1])
    len_g = prompt_len.view(-1, num_threads)
    for g in range(ids_g.shape[0]):
        m = int(len_g[g].min().item())
        if m < 8:
            continue
        same = (ids_g[g, :, :m] == ids_g[g, 0:1, :m]).all(dim=0)
        agreement = float(same.float().mean().item())
        if agreement < min_agreement:
            raise ValueError(
                f"group {g} in this batch is NOT thread-aligned: prompt-token "
                f"agreement {agreement:.2f} < {min_agreement} over {m} positions. "
                "Rows from different questions are being trained as one lattice "
                "group — dataloader/sampler order was broken upstream."
            )


def check_prompt_signature_chunks(prompts, num_threads: int, what: str = "reward batch",
                                  columns: Optional[dict[str, Sequence[Any]]] = None) -> None:
    if num_threads <= 1 or not prompts:
        return
    if columns is not None and all(c in columns for c in AGENT_GROUP_COLUMNS):
        sig_of = make_column_signature(AGENT_GROUP_COLUMNS)
        row_sigs = [sig_of({c: columns[c][i] for c in AGENT_GROUP_COLUMNS}) for i in range(len(prompts))]
    else:
        row_sigs = [prompt_signature(p) for p in prompts]
    for i in range(0, len(prompts), num_threads):
        chunk = prompts[i : i + num_threads]
        sigs = {s for s in row_sigs[i : i + num_threads] if s is not None}
        if len(sigs) > 1:
            raise ValueError(
                f"{what}: rows {i}..{i + len(chunk) - 1} form one reward group but "
                f"contain {len(sigs)} different questions — the generation batch is "
                "shuffled or shifted across group boundaries."
            )
