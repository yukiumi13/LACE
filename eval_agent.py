import hydra
from omegaconf import DictConfig, OmegaConf
import os
import json
import logging

from lace.model import *
from lace.utils.configs.loader import register_omegaconf_resolvers

register_omegaconf_resolvers()

from lace.eval.tale_agent import TaleAgentEvalConfig, TaleAgentEvalPipeline
from lace.data import prepare_dataset
from lace.utils.logger import init_log, set_log

logger = init_log(__name__, level=20)
set_log(logger, level=20)

logging.getLogger("py4j").setLevel(logging.ERROR)
logging.getLogger("py4j.java_gateway").setLevel(logging.ERROR)


@hydra.main(config_path="configs", config_name="main")
def main(cfg: DictConfig):
    OmegaConf.resolve(cfg)

    eval_cfg_dict = OmegaConf.to_container(cfg.evaluation.config, resolve=True)
    eval_config = TaleAgentEvalConfig(**eval_cfg_dict)

    logger.info(f"Model: {eval_config.model_path}")
    logger.info(f"Env: {eval_config.env_id}")
    logger.info(f"Threads: {eval_config.num_threads}")

    if cfg.env.get("wandb_project"):
        import wandb
        wandb.init(
            project=cfg.env.wandb_project,
            name=cfg.env.tag,
            config=OmegaConf.to_container(cfg, resolve=True),
        )
        logger.info(f"WandB initialized: {wandb.run.url}")

    pipeline = TaleAgentEvalPipeline(eval_config)

    dataset = None
    if hasattr(cfg, "dataset") and hasattr(cfg.dataset, "dataset_type"):
        ds_type = cfg.dataset.dataset_type
        split = cfg.dataset.get("split", "test")
        ds_config = cfg.dataset.get("config_name", None)
        logger.info(f"Loading dataset: {ds_type} config={ds_config} split={split}")
        dataset = prepare_dataset(ds_type, split, config_name=ds_config)
        logger.info(f"Loaded {len(dataset)} rows")

    results = pipeline.evaluate_games(dataset=dataset)

    output_dir = cfg.env.get("output_dir", "eval_results")
    os.makedirs(output_dir, exist_ok=True)
    output_file = os.path.join(output_dir, "tale_agent_results.json")
    with open(output_file, "w") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    logger.info(f"Results saved to {output_file}")


if __name__ == "__main__":
    main()
