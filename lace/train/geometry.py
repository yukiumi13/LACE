from __future__ import annotations

from dataclasses import dataclass

from lace.data.layout import GroupLayout


@dataclass(frozen=True)
class BatchPlan:
    layout: GroupLayout
    generation_batch_size: int | None = None

    @property
    def num_threads(self) -> int:
        return self.layout.num_threads

    @property
    def num_generations(self) -> int:
        return self.layout.num_generations

    @property
    def num_groups_per_batch(self) -> int:
        return self.layout.num_groups_per_batch

    @property
    def trl_num_generations(self) -> int:
        return self.layout.num_generations * self.layout.num_threads

    def group_std_correction(self) -> float:
        G, T = self.layout.num_generations, self.layout.num_threads
        if G <= 1 or T == 1:
            return 1.0
        import math

        return math.sqrt(T * (G - 1) / (G * T - 1))


def _check_thread_block_match(num_threads: int, model_config) -> None:
    num_blocks = getattr(model_config, "num_blocks", None)
    if num_blocks is None:
        if num_threads == 1:
            return
        raise ValueError(
            "model config has no num_blocks — is this a lattice checkpoint "
            "(ParallelQwen3SDPAConfig / ParallelLlamaSDPAConfig)? num_threads > 1 needs a "
            "lattice model; loading a plain checkpoint into a lattice run is otherwise a silent bug."
        )
    if num_threads != num_blocks:
        raise ValueError(
            f"num_threads ({num_threads}) != model num_blocks ({num_blocks}). "
            "The model would silently cross-attend across wrong thread groups. "
            "Set ++model.config.num_blocks to match training num_threads (weights are "
            "num_blocks-agnostic, the value can be changed freely at load time)."
        )


def resolve_sft_plan(
    num_threads: int,
    per_device_train_batch_size: int,
    model_config,
) -> BatchPlan:
    _check_thread_block_match(num_threads, model_config)
    if per_device_train_batch_size % num_threads != 0:
        raise ValueError(
            f"per_device_train_batch_size ({per_device_train_batch_size}) must be divisible "
            f"by num_threads ({num_threads}): batches must cut on group boundaries."
        )
    layout = GroupLayout(
        num_threads=num_threads,
        num_generations=1,
        num_groups_per_batch=per_device_train_batch_size // num_threads,
    )
    return BatchPlan(layout=layout)


def resolve_grpo_plan(
    num_threads: int,
    num_generations: int,
    generation_batch_size: int,
    model_config,
    per_device_train_batch_size: int | None = None,
) -> BatchPlan:
    _check_thread_block_match(num_threads, model_config)
    rows_per_group = num_generations * num_threads
    if generation_batch_size % rows_per_group != 0:
        raise ValueError(
            f"generation_batch_size ({generation_batch_size}) must be divisible by "
            f"num_generations x num_threads ({num_generations} x {num_threads} = {rows_per_group})."
        )
    if per_device_train_batch_size is not None and per_device_train_batch_size % num_threads != 0:
        raise ValueError(
            f"per_device_train_batch_size ({per_device_train_batch_size}) must be divisible by "
            f"num_threads ({num_threads}): every micro-batch must cut on thread-group boundaries."
        )
    layout = GroupLayout(
        num_threads=num_threads,
        num_generations=num_generations,
        num_groups_per_batch=generation_batch_size // rows_per_group,
    )
    return BatchPlan(layout=layout, generation_batch_size=generation_batch_size)
