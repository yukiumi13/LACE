from typing import Literal, Union
from pydantic import BaseModel
from peft import LoraConfig

from lace.utils.logger import init_log, set_log
logger = init_log(__name__, level=20)
set_log(logger, level=20)

class LoraConfigWrapper(BaseModel):
    method: Literal["lora"] = "lora"

    config: LoraConfig

    model_config = {
        "arbitrary_types_allowed": True
    }

    def to_peft_config(self):
        return self.config

    def model_post_init(self, context):
        logger.info(f"PEFT Config initialized:\n {self.config}")

PEFTConfigsUnion = Union[LoraConfigWrapper]
