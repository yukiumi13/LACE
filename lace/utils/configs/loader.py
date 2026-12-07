from pydantic import BaseModel, Field, TypeAdapter
from typing import Any, Dict, Annotated, Union
from pathlib import Path
from omegaconf import OmegaConf
import os
from datetime import datetime


def get_project_root() -> str:
    if env_root := os.getenv("PROJECT_HOME"):
        return env_root

    current_path = Path(__file__).resolve().parent
    root = current_path

    while root != root.parent:
        if (root / ".git").exists() or (root / "train_grpo.py").exists():
            return str(root)
        root = root.parent

    return str(Path(__file__).resolve().parents[3])

def register_omegaconf_resolvers():
    OmegaConf.register_new_resolver("project_root", get_project_root, replace=True)
    OmegaConf.register_new_resolver("env", lambda var, default=None: os.getenv(var, default), replace=True)
    OmegaConf.register_new_resolver("fname", lambda text: str(text).split('/')[-1], replace=True)
    OmegaConf.register_new_resolver("slugify", lambda text: text.replace('/', '-').replace('_', '-').lower().replace(' ', '-'), replace=True)
    OmegaConf.register_new_resolver("upper", lambda text: str(text).upper(), replace=True)
    OmegaConf.register_new_resolver("lower", lambda text: str(text).lower(), replace=True)
    OmegaConf.register_new_resolver("timestamp", lambda fmt="%Y%m%d_%H%M": datetime.now().strftime(fmt), replace=True)

    OmegaConf.register_new_resolver("add", lambda a, b: a + b, replace=True)
    OmegaConf.register_new_resolver("sub", lambda a, b: a - b, replace=True)
    OmegaConf.register_new_resolver("mul", lambda a, b: a * b, replace=True)
    OmegaConf.register_new_resolver("div", lambda a, b: a / b, replace=True)

    OmegaConf.register_new_resolver("num_gpus", lambda: int(os.environ.get("WORLD_SIZE", len(os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")))), replace=True)
    OmegaConf.register_new_resolver("hostname", lambda: os.uname().nodename.split(".")[0], replace=True)
    OmegaConf.register_new_resolver("idiv", lambda a, b: a // b, replace=True)

    OmegaConf.register_new_resolver("basename", lambda p: os.path.basename(p), replace=True)

    OmegaConf.register_new_resolver("rmspace", lambda s, sub: str(s).replace(" ", sub), replace=True)
    OmegaConf.register_new_resolver("join", lambda x, sep: join_list(x, sep), replace=True)

    OmegaConf.register_new_resolver("tuple2", lambda s: [float(s), float(s)], replace=True)
    OmegaConf.register_new_resolver("gt0", lambda s: s > 0, replace=True)
    OmegaConf.register_new_resolver("cmaxgt0", lambda s: C_max(s) > 0, replace=True)
    OmegaConf.register_new_resolver("not", lambda s: not s, replace=True)
    OmegaConf.register_new_resolver("cmaxgt0orcmaxgt0", lambda a, b: C_max(a) > 0 or C_max(b) > 0, replace=True)
    OmegaConf.register_new_resolver("slash_slice", lambda p, s, e=None: "/".join([x for x in str(p).replace('\\', '/').split('/') if x][s:e]), replace=True)
    OmegaConf.register_new_resolver("slug_slice", lambda x, s=None, e=None: '-'.join(str(x).split('/')[-1].replace('_', '-').lower().replace(' ', '-').split('-')[s:e]), replace=True)
    OmegaConf.register_new_resolver("model_name_slug", lambda p: (lambda p_str, path_obj, parts: (parts[-2] if path_obj.exists() and len(parts) >= 2 else parts[-1]).replace('_', '-').lower().replace(' ', '-'))(str(p), Path(str(p)), [x for x in str(p).replace('\\', '/').split('/') if x]), replace=True)
    OmegaConf.register_new_resolver("ifelse", lambda cond, true_val, false_val: true_val if cond else false_val, replace=True)
def config_to_primitive(config, resolve: bool = True) -> Any:
    return OmegaConf.to_container(config, resolve=resolve)

def C_max(value: Any) -> float:
    if isinstance(value, (int, float)):
        return value
    else:
        value = config_to_primitive(value)
        if not isinstance(value, list):
            raise TypeError(f"Scalar specification only supports list, got {type(value)}")
        if len(value) >= 6:
            max_value = value[2]
            for i in range(4, len(value), 2):
                max_value = max(max_value, value[i])
            value = [value[0], value[1], max_value, value[3]]
        if len(value) == 3:
            value = [0] + value
        assert len(value) == 4, f"Invalid scalar specification: {value}"
        start_step, start_value, end_value, end_step = value
        return max(start_value, end_value)

def join_list(cfg_list: list, sep: str = "_") -> str:
    return sep.join(str(x) for x in cfg_list)


register_omegaconf_resolvers()


from lace.utils.configs.sft_config import SFTConfig
from lace.utils.configs.grpo_config import GRPOConfig

ConfigsUnion = Annotated[Union[SFTConfig, GRPOConfig], Field(discriminator="task")]

def load_config_from_hydra(cfg_dict: Dict[str, Any]) -> ConfigsUnion:
    try:
        config:BaseModel = TypeAdapter(ConfigsUnion).validate_python(cfg_dict)
        config = config.resolve_paths()
        if output_dir := getattr(config.env, "output_dir", None):
            parsed_yaml_path = Path(output_dir) / "parsed_config.yaml"
            with open(parsed_yaml_path, "w") as f:
                yaml_content = OmegaConf.to_yaml(OmegaConf.create(config.model_dump()))
                f.write(yaml_content)
        return config
    except Exception as e:
        raise ValueError(f"Validation failed: {e}")

from lace.utils.logger import init_log
logger = init_log("config_loader")

from transformers import PretrainedConfig
from typing import Type, Any, Union


def inherit_config_from_base(
    custom_config_class: Type[PretrainedConfig],
    pretrained_model_path: str,
    **override_kwargs: Any,
) -> PretrainedConfig:
    base_config_dict, _ = PretrainedConfig.get_config_dict(pretrained_model_path)

    base_config_dict.update(override_kwargs)
    logger.info(f"Kwargs to override: {override_kwargs}")
    final_config = custom_config_class(**base_config_dict)

    return final_config
