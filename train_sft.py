import torch._inductor.config as torch_inductor_config
torch_inductor_config.max_autotune_gemm_backends = "ATEN,Triton"

from accelerate import Accelerator, InitProcessGroupKwargs
from datetime import timedelta
import logging
import os
import hydra
from omegaconf import DictConfig, OmegaConf
from typing import List
from lace.data import prepare_dataset
from lace.utils.opt import configure_trainable_params, statistic_requires_grad_params
from lace.utils.configs.loader import inherit_config_from_base
from lace.utils.save import backup_code
from lace.utils.logger import init_log, set_log
from lace.utils.model_loader import load_model_and_tokenizer, model_unwrap

from lace.train import ParallelSFTTrainer, ParallelSFTConfig

from lace.model import get_config_class_by_model_type, get_model_class_by_config_class
from lace.utils.configs.loader import register_omegaconf_resolvers
register_omegaconf_resolvers()

logger = init_log(__name__, level=20)
set_log(logger, level=20)

logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)

os.environ["TOKENIZERS_PARALLELISM"] = "false"


@hydra.main(version_base="1.1", config_path="configs", config_name="main")
def main(cfg: DictConfig) -> None:
    logger.info(f"Hydra Run Directory: {os.getcwd()}")
    OmegaConf.resolve(cfg)

    ddp_timeout = int(OmegaConf.select(cfg, "train.trainer.ddp_timeout") or ParallelSFTConfig.ddp_timeout)
    sync_accelerator = Accelerator(
        kwargs_handlers=[InitProcessGroupKwargs(timeout=timedelta(seconds=ddp_timeout))]
    )


    training_args = ParallelSFTConfig(
        output_dir=cfg.env.output_dir,
        run_name=cfg.env.tag,
        **OmegaConf.to_container(cfg.train.trainer, resolve=True),
    )

    if sync_accelerator.is_main_process:
        logger.info(f"{cfg.env.tag=}")

        if cfg.env.wandb_project:
            os.environ["WANDB_PROJECT"] = cfg.env.wandb_project

        backup_code(cfg.env.output_dir)

    sync_accelerator.wait_for_everyone()


    model_cfg_class = get_config_class_by_model_type(cfg.model.model_type)
    model_class = get_model_class_by_config_class(model_cfg_class)

    model_cfg = inherit_config_from_base(
        model_cfg_class,
        cfg.model.model_path,
        **OmegaConf.to_container(cfg.model, resolve=True)
    )

    logger.info(f"Model Configuration: {model_cfg.to_dict()}")

    load_kwargs = {"dtype": "bfloat16"}
    if hasattr(cfg, "load") and cfg.load:
        load_kwargs.update(cfg.load)

    model, tokenizer = load_model_and_tokenizer(
        model_name_or_path=cfg.model.model_path,
        peft_path=cfg.model.peft_path if hasattr(cfg.model, "peft_path") else None,
        model_class=model_class,
        config=model_cfg,
        **load_kwargs
    )

    if OmegaConf.select(cfg, "train.add_special_tokens"):
        from lace.utils.model_loader import add_spc_tkns
        add_spc_tkns(
            model,
            tokenizer,
            cfg.train.add_special_tokens.special_tokens,
            init_map=cfg.train.add_special_tokens.init_map if hasattr(cfg.train.add_special_tokens, "init_map") else None,
            pad_to_multiple_of=cfg.train.add_special_tokens.pad_to_multiple_of if hasattr(cfg.train.add_special_tokens, "pad_to_multiple_of") else 64
        )

    if getattr(cfg.train, "peft_merge", None):
        model = model_unwrap(model)
        model.enable_input_require_grads()
        logger.info("Merged PEFT adapter into base model for full fine-tuning.")

    if OmegaConf.select(cfg, "train.peft") is None:
        grad_patterns = OmegaConf.select(cfg, "train.grad_patterns_by_type")
        grad_global = OmegaConf.select(cfg, "train.grad_global_params")
        if grad_patterns or grad_global:
            logger.info("Configuring trainable parameters...")
            configure_trainable_params(model, grad_patterns, grad_global)

    optimizer = None
    statistic_requires_grad_params(model)


    dataset_kwargs = OmegaConf.to_container(cfg.dataset.get("params", {}) or {}, resolve=True)
    train_dataset = prepare_dataset(cfg.dataset.dataset_type, "train", **dataset_kwargs)
    logger.info(f"Train dataset: {len(train_dataset)} rows, columns: {train_dataset.column_names}")

    try:
        eval_dataset = prepare_dataset(cfg.dataset.dataset_type, "test", **dataset_kwargs)
    except Exception as e:
        eval_dataset = None
        logger.warning(f"Evaluation dataset could not be prepared: {e}")

    callbacks: List = []

    logger.info("==================================================")
    logger.info(f"Starting Parallel SFT...")
    logger.info(f"Model: {cfg.model.model_path}")
    logger.info(f"Dataset: {cfg.dataset.dataset_type}")
    logger.info(f"num_threads: {training_args.num_threads}")
    logger.info("==================================================")


    trainer = ParallelSFTTrainer(
        model=model,
        processing_class=tokenizer,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        callbacks=callbacks,
        optimizers=(optimizer, None),
        peft_config=None,
    )

    logger.info(f"Starting SFT training for {training_args.num_train_epochs} epochs...")
    if training_args.resume_from_checkpoint is not None:
        trainer.train(resume_from_checkpoint=training_args.resume_from_checkpoint)
    else:
        trainer.train()

    logger.info("Training finished. Saving final model...")
    trainer.save_model(cfg.env.output_dir)
    logger.info(f"Final Model saved at {cfg.env.output_dir}")


if __name__ == "__main__":
    main()
