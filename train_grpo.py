import torch
import torch._inductor.config as torch_inductor_config
torch_inductor_config.max_autotune_gemm_backends = "ATEN,Triton"

from accelerate import PartialState
from datetime import timedelta
import logging
import os
import hydra
from omegaconf import DictConfig, OmegaConf
from pydantic import BaseModel
from lace.utils.configs.loader import load_config_from_hydra, inherit_config_from_base
from lace.data import prepare_dataset
from lace.utils.save import backup_code
from lace.utils.logger import init_log, set_log
from lace.utils.model_loader import load_model_and_tokenizer, model_unwrap
from lace.utils.opt import statistic_requires_grad_params, configure_trainable_params

from lace.train.grpo_trainer import AgentParallelGRPOTrainer
from lace.train.grpo_config import AgentParallelGRPOConfig
from lace.train.rewards import prepare_rewards, reward_funcs_of
from lace.train.trainer_utils import resolve_response_schema
try:
    from lace.train.agent.tale_env import tale_env_factory
    _tale_import_error = None
except ImportError as e:
    tale_env_factory, _tale_import_error = None, e

from lace.model import *

logger = init_log(__name__, level=20)
set_log(logger, level=20)

os.environ["TOKENIZERS_PARALLELISM"] = "false"


@hydra.main(version_base="1.1", config_path="configs", config_name="main")
def main(cfg: DictConfig) -> None:
    print(f"Hydra Run Directory: {os.getcwd()}")
    logging.getLogger("py4j").setLevel(logging.ERROR)
    logging.getLogger("py4j.java_gateway").setLevel(logging.ERROR)

    try:
        cfg: BaseModel = load_config_from_hydra(OmegaConf.to_container(cfg, resolve=True))
        logger.info("Configuration validated successfully")
    except Exception as e:
        logger.error(f"Configuration validation failed: {e}")
        raise e

    ddp_timeout = int(cfg.train.trainer.get("ddp_timeout", AgentParallelGRPOConfig.ddp_timeout))
    ddp_state = PartialState(timeout=timedelta(seconds=ddp_timeout))


    training_args = AgentParallelGRPOConfig(
        output_dir=cfg.env.output_dir,
        run_name=cfg.env.tag,
        **cfg.train.trainer,
    )

    logger.info(f"Training Arguments: {training_args}")

    if ddp_state.is_main_process:
        logger.info(f"{cfg.env.tag=}")

        if cfg.env.wandb_project:
            os.environ["WANDB_PROJECT"] = cfg.env.wandb_project

        backup_code(cfg.env.output_dir)

    ddp_state.wait_for_everyone()


    model_cfg_class = get_config_class_by_model_type(cfg.model.model_type)
    model_class = get_model_class_by_config_class(model_cfg_class)

    model_cfg = inherit_config_from_base(
        model_cfg_class,
        cfg.model.model_path,
        **cfg.model.model_dump()
    )

    logger.info(f"Model Configuration: {model_cfg}")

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

    if cfg.train.add_special_tokens:
        from lace.utils.model_loader import add_spc_tkns
        add_spc_tkns(
            model,
            tokenizer,
            cfg.train.add_special_tokens.special_tokens,
            init_map=cfg.train.add_special_tokens.init_map if hasattr(cfg.train.add_special_tokens, "init_map") else None,
            pad_to_multiple_of=cfg.train.add_special_tokens.pad_to_multiple_of if hasattr(cfg.train.add_special_tokens, "pad_to_multiple_of") else 64
        )

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    if getattr(cfg.train, "peft_merge", None):
        model = model_unwrap(model)
        model.enable_input_require_grads()
        logger.info("Merged PEFT adapter into base model for full fine-tuning.")

    if cfg.train.peft is None:
        logger.info("Configuring trainable parameters...")
        configure_trainable_params(
            model,
            cfg.train.grad_patterns_by_type,
            cfg.train.grad_global_params
        )
        model.enable_input_require_grads()

    optimizer = None
    statistic_requires_grad_params(model)


    dataset_params = cfg.dataset.params if hasattr(cfg.dataset, 'params') and cfg.dataset.params else {}
    if isinstance(dataset_params, dict):
        dataset_kwargs = {k: v for k, v in dataset_params.items() if v is not None}
    else:
        dataset_kwargs = {k: v for k, v in (dataset_params.model_dump() if hasattr(dataset_params, 'model_dump') else {}).items() if v is not None}

    logger.info(f"Loading dataset: {cfg.dataset.dataset_type}")
    train_dataset = prepare_dataset(cfg.dataset.dataset_type, "train", **dataset_kwargs)
    logger.info(f"Train dataset: {len(train_dataset)} rows")

    eval_dataset = None
    try:
        eval_dataset = prepare_dataset(cfg.dataset.dataset_type, "test", **dataset_kwargs)
        logger.info(f"Eval dataset: {len(eval_dataset)} rows")
    except Exception as e:
        logger.warning(f"No eval split found: {e}")


    logger.info("Preparing reward functions...")
    reward_funcs_dict = prepare_rewards(
        cfg.train.rewards,
        device=ddp_state.device,
        tokenizer=tokenizer,
    )
    reward_funcs_list = reward_funcs_of(reward_funcs_dict)
    logger.info(f"Initialized {len(reward_funcs_list)} reward functions: "
                f"{[getattr(f, '__name__', type(f).__name__) for f in reward_funcs_list]}")


    logger.info("==================================================")
    logger.info(f"Starting Agent Parallel GRPO...")
    logger.info(f"Model: {cfg.model.model_path}")
    logger.info(f"Dataset: {cfg.dataset.dataset_type}")
    env_name = getattr(cfg.train, "environment", None)
    if env_name is None:
        env_factory = None
    elif env_name == "tale":
        if tale_env_factory is None:
            raise ImportError("train.environment=tale needs TALE-Suite (`import tales`; put "
                              "third_party/tale_suite on PYTHONPATH)") from _tale_import_error
        env_factory = tale_env_factory
    elif env_name == "hotpotqa":
        from lace.train.agent.hotpotqa_env import hotpotqa_env_factory
        env_factory = hotpotqa_env_factory(cfg.train.hotpotqa_index_dir)
    elif env_name == "webshop":
        from lace.train.agent.webshop_env import webshop_env_factory
        env_factory = webshop_env_factory(cfg.train.webshop_store_dir)
    else:
        raise ValueError(f"unknown train.environment {env_name!r} (unset | tale | hotpotqa | webshop)")
    use_env = env_factory is not None
    if use_env:
        logger.info(f"Environment: {env_name}")
    else:
        logger.info(f"Environment: None (standard GRPO)")
    logger.info(f"Number of reward functions: {len(reward_funcs_list)}")
    logger.info("==================================================")

    if use_env:
        applied = resolve_response_schema(
            tokenizer, getattr(cfg.train, "response_schema", None)
        )
        logger.info(f"Response schema: {applied}")

    callbacks = []
    from lace.utils.save import SaveBestModelCallback
    save_best_callback = SaveBestModelCallback(monitor_metric="reward")
    callbacks.append(save_best_callback)

    trainer = AgentParallelGRPOTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        processing_class=tokenizer,
        reward_funcs=reward_funcs_list,
        environment_factory=env_factory,
        optimizers=(optimizer, None),
        callbacks=callbacks,
        peft_config=cfg.train.peft.to_peft_config() if cfg.train.peft is not None else None,
    )

    save_best_callback.trainer = trainer


    logger.info(f"Starting training for {training_args.num_train_epochs} epochs...")
    if training_args.resume_from_checkpoint is not None:
        resume = training_args.resume_from_checkpoint
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            picks = [None] * torch.distributed.get_world_size()
            torch.distributed.all_gather_object(picks, resume)
            if len(set(picks)) != 1:
                raise RuntimeError(f"ranks disagree on resume_from_checkpoint: {sorted(set(picks))}")
        logger.info(f"Resuming from checkpoint: {resume}")
        trainer.train(resume_from_checkpoint=resume)
    else:
        trainer.train()


    logger.info("Training finished. Saving final model...")
    trainer.save_model(cfg.env.output_dir)
    logger.info(f"Final Model saved at {cfg.env.output_dir}")


if __name__ == "__main__":
    main()
