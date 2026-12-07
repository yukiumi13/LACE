from dataclasses import dataclass, field
from pathlib import Path

from trl.trainer.grpo_config import GRPOConfig

DEEPSPEED_CONFIG = str(Path(__file__).resolve().parents[2] / "configs" / "train" / "ddp" / "ds_z2.json")


@dataclass
class AgentParallelGRPOConfig(GRPOConfig):
    per_device_train_batch_size: int = 4
    gradient_accumulation_steps: int = 8
    num_generations: int | None = 4
    num_generations_eval: int | None = 4
    lr_scheduler_type: str = "cosine"
    warmup_steps: float = 0.01
    warmup_ratio: float | None = 0.0
    bf16: bool | None = True
    gradient_checkpointing_kwargs: dict | None = field(default_factory=lambda: {"use_reentrant": False})
    deepspeed: str | None = DEEPSPEED_CONFIG
    ddp_timeout: int = 7200
    dataloader_num_workers: int = 12
    report_to: str | list[str] | None = "wandb"
    logging_steps: float = 1
    save_only_model: bool = True
    save_total_limit: int | None = 6
    do_train: bool = True
    eval_steps: float | None = 500
    save_steps: float = 50
    top_p: float = 0.95
    top_k: int = 20
    min_p: float | None = 0.0
    vllm_importance_sampling_correction: bool = False

    num_threads: int = field(
        default=4,
        metadata={
            "help": "Number of parallel threads per group."
        },
    )

    generation_chunk_groups: int | None = field(
        default=None,
        metadata={
            "help": "Rollout memory cap: max thread groups (T rows each) per HF "
            "generate() call. The generation batch is split into group-aligned "
            "chunks generated sequentially, so rollout peak memory no longer "
            "scales with generation_batch_size * T. None = single generate() "
            "call (trl default). Ignored under vLLM (the server batches "
            "internally). A thread group can never be split below T rows: "
            "cross-thread attention needs all T threads in one forward."
        },
    )

    decode_aligned_attention: bool = field(
        default=False,
        metadata={
            "help": "Give the training forward the attention mask HF generate() decoded "
            "with: 1 on every completion position. trl builds it from completion_mask, "
            "which is 0 on a stop row's trailing pads (beyond the one kept) and on the "
            "whole completion of a length-capped row (mask_truncated_completions). The "
            "loss mask is unchanged. A no-op for the loss of a model without thread-axis "
            "attention; for a lattice model it makes a thread's training logprobs see "
            "the same sibling states as at decode."
        },
    )

    rollout_backend: str = field(
        default="hf",
        metadata={
            "help": "Rollout generation: 'hf' (trl's HF generate path) or 'sglang' (a per-rank "
            "lace.model.sglang engine in trl's colocated vLLM seat: LatticeEngine for lattice "
            "checkpoints, PlainEngine for plain Qwen3)."
        },
    )

    sglang_args: dict | None = field(
        default_factory=lambda: {"mem_fraction_static": 0.30, "max_running_groups": 8},
        metadata={
            "help": "sglang server args for the rollout engine (rollout_backend='sglang'); "
            "mem_fraction_static is required (the engine shares the GPU with training)."
        },
    )

    def __post_init__(self):
        super().__post_init__()
        if self.rollout_backend not in ("hf", "sglang"):
            raise ValueError(f"rollout_backend must be 'hf' or 'sglang', got {self.rollout_backend!r}")
        if self.rollout_backend == "sglang" and self.use_vllm:
            raise ValueError("rollout_backend='sglang' takes trl's vLLM seat; leave use_vllm False")
