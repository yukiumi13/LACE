from typing import Dict, Optional, Type

from accelerate import Accelerator
from omegaconf import DictConfig

from .base import BaseEvalPipeline
from .benchmarks import (
    LiveBenchEvalConfig,
    LiveBenchEvalPipeline,
    MathEvalConfig,
    MathEvalPipeline,
)
from .hotpotqa.agent import HotpotQAAgentEvalConfig, HotpotQAAgentEvalPipeline
from .webshop.agent import WebShopAgentEvalConfig, WebShopAgentEvalPipeline

EVAL_PIPELINE_REGISTRY: Dict[str, Dict[str, Type]] = {
    "math": {"pipeline": MathEvalPipeline, "config": MathEvalConfig},
    "livebench": {"pipeline": LiveBenchEvalPipeline, "config": LiveBenchEvalConfig},
    "hotpotqa_agent": {"pipeline": HotpotQAAgentEvalPipeline, "config": HotpotQAAgentEvalConfig},
    "webshop_agent": {"pipeline": WebShopAgentEvalPipeline, "config": WebShopAgentEvalConfig},
}


def prepare_eval_pipeline(eval_config: DictConfig, accelerator: Optional[Accelerator]) -> BaseEvalPipeline:
    pipeline_type = eval_config.pipeline_type
    if pipeline_type not in EVAL_PIPELINE_REGISTRY:
        raise ValueError(
            f"Unknown evaluation pipeline type: {pipeline_type}. Available: {sorted(EVAL_PIPELINE_REGISTRY)}"
        )

    registry_entry = EVAL_PIPELINE_REGISTRY[pipeline_type]
    pipeline_class = registry_entry["pipeline"]
    config_class = registry_entry["config"]

    config_instance = config_class(**eval_config.config)

    return pipeline_class(config=config_instance, accelerator=accelerator)


__all__ = ["prepare_eval_pipeline", "EVAL_PIPELINE_REGISTRY"]
