from typing import Optional, List, Dict, Literal, Union, Any
from pydantic import  Field


from .base_config import BaseConfig, AutoExtraBaseModel, ModelConfig, DatasetConfig, SpecialTokensConfig
from .peft_config import PEFTConfigsUnion
from lace.train.rewards import RewardsListField


class GRPOTrainingConfig(AutoExtraBaseModel):
    optimizer: Optional[str] = None

    grad_patterns_by_type: Optional[Dict[str, Union[List[str], str]]] = None

    grad_global_params: Optional[List[str]] = None

    trainable_patterns_by_type: Optional[Dict[str, Optional[List[str]]]] = None
    trainable_global_params: Optional[List[str]] = None

    trainer: Dict[str, Any] = Field(default_factory=dict)
    peft: Optional[PEFTConfigsUnion] = None
    rewards: RewardsListField
    peft_merge: bool = False

    add_special_tokens: Optional[SpecialTokensConfig] = None

    environment: Optional[Literal["tale", "hotpotqa", "webshop"]] = None
    hotpotqa_index_dir: Optional[str] = None
    webshop_store_dir: Optional[str] = None

class GRPOConfig(BaseConfig):
    task: Literal["grpo"]
    model: ModelConfig
    train: GRPOTrainingConfig
    dataset: DatasetConfig
