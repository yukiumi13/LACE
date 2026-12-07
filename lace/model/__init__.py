import transformers
from transformers import AutoConfig, AutoModel, AutoModelForCausalLM

from .config import ParallelQwen3SDPAConfig
from .lattice import ParallelQwen3SDPAForCausalLM, ParallelQwen3SDPAModel

AutoConfig.register("parallel-qwen3-sdpa", ParallelQwen3SDPAConfig, exist_ok=True)
AutoModel.register(ParallelQwen3SDPAConfig, ParallelQwen3SDPAForCausalLM, exist_ok=True)
AutoModelForCausalLM.register(ParallelQwen3SDPAConfig, ParallelQwen3SDPAForCausalLM, exist_ok=True)

transformers.ParallelQwen3SDPAForCausalLM = ParallelQwen3SDPAForCausalLM
transformers.ParallelQwen3SDPAConfig = ParallelQwen3SDPAConfig

from .lattice_llama import (
    ParallelLlamaSDPAConfig,
    ParallelLlamaSDPAForCausalLM,
    ParallelLlamaSDPAModel,
)

AutoConfig.register("parallel-llama-sdpa", ParallelLlamaSDPAConfig, exist_ok=True)
AutoModel.register(ParallelLlamaSDPAConfig, ParallelLlamaSDPAModel, exist_ok=True)
AutoModelForCausalLM.register(ParallelLlamaSDPAConfig, ParallelLlamaSDPAForCausalLM, exist_ok=True)

transformers.ParallelLlamaSDPAForCausalLM = ParallelLlamaSDPAForCausalLM
transformers.ParallelLlamaSDPAConfig = ParallelLlamaSDPAConfig

from transformers import CONFIG_MAPPING, MODEL_FOR_CAUSAL_LM_MAPPING


def get_config_class_by_model_type(model_type: str):
    if model_type in CONFIG_MAPPING:
        return CONFIG_MAPPING[model_type]
    raise ValueError(
        f"Model type '{model_type}' is not found in either the custom registry "
        f"or the standard transformers `CONFIG_MAPPING`."
    )


def get_model_class_by_config_class(config_class):
    if config_class in MODEL_FOR_CAUSAL_LM_MAPPING:
        return MODEL_FOR_CAUSAL_LM_MAPPING[config_class]
    raise ValueError(
        f"Could not find a registered ModelForCausalLM for config class "
        f"'{config_class.__name__}'. Please check your custom registry and registrations."
    )
