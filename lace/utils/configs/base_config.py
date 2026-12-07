from typing import Optional, Dict, Any, Literal, List
from pathlib import Path
from pydantic import BaseModel, model_validator, Field
from lace.utils.logger import init_log, set_log

try:
    from rich.markup import escape
except ImportError:
    def escape(s): return s

logger = init_log(__name__, level=20)
set_log(logger, level=20)

class EnvConfig(BaseModel):
    output_dir: str
    wandb_project: Optional[str] = None
    tag: Optional[str] = None
    log_all_ranks: bool = False

class BaseConfig(BaseModel):
    task: Literal["sft", "grpo"]
    env: EnvConfig
    accelerate: Optional[Dict[str, Any]] = None
    load: Dict[str, Any] = Field(default_factory=dict)

    class Config:
        extra = "allow"
        validate_assignment = True

    def resolve_paths(self):
        Path(self.env.output_dir).mkdir(parents=True, exist_ok=True)
        return self

    def to_dict(self) -> Dict[str, Any]:
        return self.model_dump()

class AutoExtraBaseModel(BaseModel):
    class Config:
        extra = "allow"
        validate_assignment = False


    @model_validator(mode='after')
    def _warn_and_set_extra_fields(self):
        if self.model_extra:
            class_name = self.__class__.__name__
            logger.warning(f"Extra fields provided to {class_name}:")
            for key, value in self.model_extra.copy().items():
                logger.warning(escape(f"           {key}={value}"))
                setattr(self, key, value)
        return self


class ModelConfig(AutoExtraBaseModel):
    model_path: str
    peft_path: Optional[str] = None
    architectures: Optional[List[str]] = None
    model_type: Optional[str] = None
    num_parallel_layers: Optional[int] = None
    num_blocks: Optional[int] = None
    block_length: Optional[int] = None

class DatasetConfig(AutoExtraBaseModel):
    dataset_type: str
    params: Optional[Dict[str, Any]] = None

class SpecialTokensConfig(AutoExtraBaseModel):
    special_tokens: Optional[List[str]] = None
    init_map: Optional[Dict[str, str]] = None
    pad_to_multiple_of: Optional[int] = 64
