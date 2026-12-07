from typing import List, Dict, Literal, Optional, Any
from pydantic import Field

from .base_config import BaseConfig, AutoExtraBaseModel, ModelConfig, DatasetConfig, SpecialTokensConfig
from .peft_config import PEFTConfigsUnion

from lace.utils.logger import init_log, set_log
logger = init_log(__name__, level=20)
set_log(logger, level=20)


class TrainingConfig(AutoExtraBaseModel):
    optimizer: Optional[str] = None
    assistant_only_loss: bool = False
    grad_patterns_by_type: Optional[Dict[str, Optional[List[str]]]] = None
    grad_global_params: Optional[List[str]] = None

    trainer: Dict[str, Any] = Field(default_factory=dict)
    peft: Optional[PEFTConfigsUnion] = None

    add_special_tokens: Optional[SpecialTokensConfig] = None


class SFTConfig(BaseConfig):
    task: Literal["sft"]
    model: ModelConfig
    train: TrainingConfig
    dataset: DatasetConfig
