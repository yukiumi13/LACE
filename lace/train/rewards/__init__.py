from typing import Annotated, Any, Dict, List, Union

from pydantic import BeforeValidator

from .correctness import CorrectnessReward, CorrectnessRewardConfig
from .diversity import DiversityReward, DiversityRewardConfig
from .format import FormatReward, FormatRewardConfig
from .hotpotqa_answer import HotpotQAAnswerReward, HotpotQAAnswerRewardConfig
from .tale_score import TaleScoreReward, TaleScoreRewardConfig
from .webshop_score import WebShopScoreReward, WebShopScoreRewardConfig

REGISTRY: Dict[str, tuple] = {
    "correctness": (CorrectnessRewardConfig, CorrectnessReward),
    "format": (FormatRewardConfig, FormatReward),
    "diversity": (DiversityRewardConfig, DiversityReward),
    "tale_score": (TaleScoreRewardConfig, TaleScoreReward),
    "webshop_score": (WebShopScoreRewardConfig, WebShopScoreReward),
    "hotpotqa_answer": (HotpotQAAnswerRewardConfig, HotpotQAAnswerReward),
}

_RewardConfig = Union[tuple(config for config, _ in REGISTRY.values())]
RewardsDicts = Dict[str, Union[_RewardConfig, List[_RewardConfig]]]


def rewards_map_to_dict(v: Any) -> RewardsDicts:
    if not isinstance(v, dict):
        return v
    out: dict = {}
    for k, raw in v.items():
        if k not in REGISTRY:
            raise ValueError(f"Unknown reward key: {k}; known: {sorted(REGISTRY)}")
        model = REGISTRY[k][0]
        out[k] = [model(**item) for item in raw] if isinstance(raw, list) else model(**raw)
    return out


RewardsListField = Annotated[RewardsDicts, BeforeValidator(rewards_map_to_dict)]


def prepare_rewards(config: RewardsDicts, **kwargs) -> Dict[str, Any]:
    instances: Dict[str, Any] = {}
    for name, cfg in config.items():
        if name not in REGISTRY:
            raise ValueError(f"Unknown reward name: {name}")
        reward_class = REGISTRY[name][1]
        instances[name] = [reward_class(c, **kwargs) for c in cfg] if isinstance(cfg, list) else reward_class(cfg, **kwargs)
    return instances


def reward_funcs_of(instances: Dict[str, Any]) -> List[Any]:
    funcs = [f for v in instances.values() for f in (v if isinstance(v, list) else [v])]
    names = [getattr(f, "__name__", type(f).__name__) for f in funcs]
    if len(set(names)) != len(names):
        raise ValueError(f"reward channels must have distinct names, got {names}")
    return funcs
