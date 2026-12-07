from __future__ import annotations

from typing import List

from pydantic import BaseModel


class WebShopScoreRewardConfig(BaseModel):
    weight: float
    goal_column: str = "gid"


class WebShopScoreReward:
    def __init__(self, config: WebShopScoreRewardConfig, **kwargs):
        self.cfg = config
        self.weight = config.weight
        self.__name__ = "webshop_score"

    def __call__(self, completions, num_threads, environments=None, **kwargs) -> List[float]:
        if environments is None or len(environments) != len(completions):
            raise RuntimeError("webshop_score reads the purchase from trl's `environments` "
                               "(train.environment: webshop)")
        goals = kwargs[self.cfg.goal_column]
        out = []
        for g in range(0, len(completions), num_threads):
            gids = set(goals[g:g + num_threads])
            if len(gids) != 1:
                raise ValueError(f"group starting at row {g} mixes goals {sorted(gids)}")
            envs = environments[g:g + num_threads]
            if any(e.session is None or e.session.goal["gid"] != goals[g] for e in envs):
                raise RuntimeError(f"group starting at row {g}: environment goal does not match the row's gid")
            out.append(max(e.score for e in envs) * self.weight)
        return out
