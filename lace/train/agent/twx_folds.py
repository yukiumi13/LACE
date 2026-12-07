from __future__ import annotations

import gymnasium as gym
from tales.textworld_express.twx_env import TASKS, TextWorldExpressEnv

FOLDS = ("train", "dev")
_TWX_SPLIT = {"train": "train", "dev": "valid"}


class _FoldReset:
    def __init__(self, env, fold: str):
        self._env, self._fold = env, fold

    def reset(self, **kwargs):
        if kwargs.get("gameFold") != "test":
            raise RuntimeError(f"tales TWX reset passed gameFold={kwargs.get('gameFold')!r}, expected 'test'")
        kwargs["gameFold"] = self._fold
        return self._env.reset(**kwargs)

    def __getattr__(self, name):
        return getattr(self._env, name)


class TWXFoldEnv(TextWorldExpressEnv):
    def __init__(self, game_name, game_params, fold: str, **kwargs):
        if fold not in FOLDS:
            raise ValueError(f"fold must be one of {FOLDS} (the test fold is tales' own env), got {fold!r}")
        super().__init__(game_name, game_params, split=_TWX_SPLIT[fold], **kwargs)
        self.env = _FoldReset(self.env, fold)


def env_id(fold: str, task: str = "CookingWorld") -> str:
    return f"lace/TWX{task}-{fold}-v0"


for _task, _game, _params in TASKS:
    if _task != "CookingWorld":
        continue
    for _fold in FOLDS:
        if env_id(_fold, _task) not in gym.registry:
            gym.register(
                id=env_id(_fold, _task),
                entry_point="lace.train.agent.twx_folds:TWXFoldEnv",
                kwargs={"game_name": _game, "game_params": _params, "fold": _fold},
            )
