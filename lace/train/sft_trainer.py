from datasets import Dataset
from torch.utils.data import Sampler
from trl import SFTTrainer

from lace.data.layout import check_prompt_group_alignment, validate_grouped_dataset
from lace.train.geometry import resolve_sft_plan
from lace.train.label_loss import WeightedLabelTokenLoss, label_tag_token_ids
from lace.train.sampler import ChunkedParallelRepeatSampler
from lace.utils.logger import init_log, set_log

logger = init_log(__name__)
set_log(logger, log_all_ranks=True)


class ParallelSFTTrainer(SFTTrainer):
    def __init__(self, *args, **kwargs):
        config = kwargs.get("args") or (args[1] if len(args) > 1 else None)
        if config is not None:
            config.shuffle_dataset = False

        num_threads = getattr(config, "num_threads", 4) if config is not None else 4

        train_dataset = kwargs.get("train_dataset") or (args[3] if len(args) > 3 else None)
        eval_dataset = kwargs.get("eval_dataset") or (args[4] if len(args) > 4 else None)
        if train_dataset is not None:
            validate_grouped_dataset(train_dataset, num_threads, what="train_dataset")
        if eval_dataset is not None and not isinstance(eval_dataset, dict):
            validate_grouped_dataset(eval_dataset, num_threads, what="eval_dataset")

        label_weight = float(getattr(config, "label_token_weight", 1.0)) if config is not None else 1.0
        if label_weight != 1.0:
            if kwargs.get("compute_loss_func") is not None:
                raise ValueError(
                    "label_token_weight != 1.0 installs its own compute_loss_func; "
                    "passing another one is ambiguous."
                )
            if getattr(config, "loss_type", None) != "nll" or getattr(config, "use_liger_kernel", False):
                raise ValueError(
                    f"label_token_weight={label_weight} needs full logits: set "
                    "++train.trainer.loss_type=nll (trl's default 'chunked_nll' patches "
                    "the forward to skip logit materialization; liger kernels likewise)."
                )
            tokenizer = kwargs.get("processing_class") or (args[5] if len(args) > 5 else None)
            if tokenizer is None:
                raise ValueError("label_token_weight != 1.0 requires processing_class (tokenizer).")
            tag_ids = label_tag_token_ids(tokenizer)
            kwargs["compute_loss_func"] = WeightedLabelTokenLoss(
                list(tag_ids.values()), label_weight
            )
            logger.info(f"Label-token weighted loss ON: weight={label_weight}, tags={tag_ids}")

        super().__init__(*args, **kwargs)

        if train_dataset is not None and self.train_dataset is not None:
            n_before, n_after = len(train_dataset), len(self.train_dataset)
            if n_after != n_before:
                raise ValueError(
                    f"SFTTrainer dataset preparation changed the row count "
                    f"({n_before} -> {n_after}). With grouped parallel data this shifts "
                    "every group after the first dropped row (usual cause: a prompt "
                    "alone reaching max_length gets the whole row dropped by the "
                    "fully-masked filter). Raise max_length or drop the offending "
                    "GROUPS offline; group alignment cannot survive row drops."
                )

        self.batch_plan = resolve_sft_plan(
            num_threads=num_threads,
            per_device_train_batch_size=self.args.per_device_train_batch_size,
            model_config=self.model.config,
        )


    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        if "input_ids" in inputs and "labels" in inputs:
            check_prompt_group_alignment(
                inputs["input_ids"], inputs["labels"], self.batch_plan.num_threads
            )
        return super().compute_loss(
            model, inputs, return_outputs=return_outputs, num_items_in_batch=num_items_in_batch
        )


    def _get_train_sampler(self, dataset: Dataset | None = None) -> Sampler:
        if dataset is None:
            dataset = self.train_dataset
        plan = self.batch_plan
        return ChunkedParallelRepeatSampler(
            data_source=dataset,
            num_generations_per_group=plan.num_generations,
            num_threads_per_group=plan.num_threads,
            num_groups_per_batch=plan.num_groups_per_batch,
            replica_pad_count=1,
            shuffle=bool(getattr(self.args, "group_shuffle", True)),
            seed=self.args.seed,
        )

    def _get_eval_sampler(self, eval_dataset) -> Sampler:
        plan = self.batch_plan
        eval_bs = self.args.per_device_eval_batch_size
        if eval_bs % plan.num_threads != 0:
            raise ValueError(
                f"per_device_eval_batch_size ({eval_bs}) must be a multiple of "
                f"num_threads ({plan.num_threads}): eval batches must cut on group "
                "boundaries or the lattice attends across group fragments. Set "
                "++train.trainer.per_device_eval_batch_size accordingly."
            )
        return ChunkedParallelRepeatSampler(
            data_source=eval_dataset,
            num_generations_per_group=1,
            num_threads_per_group=plan.num_threads,
            num_groups_per_batch=eval_bs // plan.num_threads,
            shuffle=False,
            seed=self.args.seed,
        )
