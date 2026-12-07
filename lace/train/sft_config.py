from dataclasses import dataclass, field

from trl.trainer.sft_config import SFTConfig

from lace.train.grpo_config import DEEPSPEED_CONFIG


@dataclass
class ParallelSFTConfig(SFTConfig):
    per_device_train_batch_size: int = 4
    gradient_accumulation_steps: int = 3
    lr_scheduler_type: str = "cosine"
    warmup_steps: float = 0.01
    bf16: bool | None = True
    completion_only_loss: bool | None = True
    pad_to_multiple_of: int | None = 512
    gradient_checkpointing_kwargs: dict | None = field(default_factory=lambda: {"use_reentrant": False})
    deepspeed: str | None = DEEPSPEED_CONFIG
    ddp_timeout: int = 7200
    dataloader_num_workers: int = 12
    report_to: str | list[str] | None = "wandb"
    logging_steps: float = 5
    save_steps: float = 100
    save_only_model: bool = True
    save_total_limit: int | None = 3
    eval_steps: float | None = 1000

    num_threads: int = field(
        default=4,
        metadata={
            "help": "Number of parallel threads per group."
        },
    )
    group_shuffle: bool = field(
        default=True,
        metadata={
            "help": "Shuffle the ORDER of thread groups between epochs (rows within a "
            "group always stay contiguous and in thread order). This is the only safe "
            "shuffle for parallel data; trl's shuffle_dataset is row-level and stays "
            "forcibly disabled."
        },
    )

    label_token_weight: float = field(
        default=1.0,
        metadata={
            "help": "Multiplier on the cross-entropy of the self-assessment label "
            "tokens ([[best]] / [[success]] / [[fail]], lace.data.format_spec.SA_LABELS). "
            "1.0 = plain uniform-token SFT (default, no behaviour change). The label is "
            "3 tokens out of a ~950-token completion, i.e. ~0.3% of the loss, so the "
            "signal that decides which path wins is otherwise a rounding error next to "
            "the reasoning tokens. Implemented via Trainer.compute_loss_func; see "
            "lace/train/label_loss.py."
        },
    )

    def __post_init__(self):
        super().__post_init__()
        if self.shuffle_dataset:
            self.shuffle_dataset = False
