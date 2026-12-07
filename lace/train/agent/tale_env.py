from __future__ import annotations

import json
import logging
from typing import Any

import gymnasium as gym
import tales  # noqa: F401

from lace.train.agent import twx_folds  # noqa: F401

logger = logging.getLogger(__name__)


class TaleEnv:
    def __init__(self) -> None:
        self._gym_env: gym.Env | None = None
        self._done: bool = False
        self._score: int = 0
        self._max_score: int = 1
        self._steps: int = 0
        self._max_steps: int = 50
        self._last_obs: str = ""
        self._admissible_commands: list[str] | None = None
        self._action_history: list[str] = []
        self._walkthrough: list[str] = []
        self._warm_steps: int = 0


    def reset(
        self,
        *,
        prompt: Any = None,
        env_id: str = "",
        game_seed: int = 0,
        warm_actions: list[str] | None = None,
        walkthrough: list[str] | None = None,
        max_steps: int = 50,
        **kwargs,
    ) -> str | None:
        if self._gym_env is not None:
            try:
                self._gym_env.close()
            except Exception:
                pass

        self._gym_env = gym.make(env_id, disable_env_checker=True)
        obs, info = self._gym_env.reset(seed=game_seed)

        self._score = info.get("score", 0)
        self._max_score = info.get("max_score", 1) or 1
        self._done = False
        self._steps = 0
        self._max_steps = max_steps
        self._last_obs = obs
        self._admissible_commands = info.get("admissible_commands")
        self._walkthrough = walkthrough or []
        self._action_history = []

        for action in (warm_actions or []):
            if self._done:
                break
            obs, reward, done, info = self._gym_env.step(action)
            self._score = info.get("score", self._score)
            self._max_score = info.get("max_score", self._max_score) or 1
            self._done = done
            self._steps += 1
            self._last_obs = obs
            self._admissible_commands = info.get("admissible_commands")

        self._warm_steps = len(warm_actions or [])

        return None


    def take_action(self, action: str) -> str:
        """Execute an action in the text game environment.

        Args:
            action: A single text command to execute (e.g. "open fridge",
                "take eggs", "go north"). Must be one action per call.

        Returns:
            JSON string with observation, available commands, reward, score,
            and whether the episode is done.
        """
        if self._gym_env is None:
            return json.dumps({"error": "Environment not initialized."})

        if self._done:
            return json.dumps({
                "observation": "The game has ended.",
                "done": True,
                "score": self._score,
                "max_score": self._max_score,
            })

        if self._steps >= self._max_steps:
            self._done = True
            return json.dumps({
                "observation": "Maximum number of steps reached.",
                "done": True,
                "score": self._score,
                "max_score": self._max_score,
            })

        obs, reward, done, info = self._gym_env.step(action)
        self._score = info.get("score", self._score)
        self._max_score = info.get("max_score", self._max_score) or 1
        self._done = done
        self._steps += 1
        self._action_history.append(action)
        self._last_obs = obs
        self._admissible_commands = info.get("admissible_commands")

        result = {
            "observation": obs,
            "reward": float(reward),
            "done": done,
            "score": self._score,
            "max_score": self._max_score,
        }
        if self._admissible_commands is not None:
            result["admissible_commands"] = self._admissible_commands

        return json.dumps(result)


    @property
    def normalized_score(self) -> float:
        return self._score / self._max_score if self._max_score > 0 else 0.0


    @property
    def model_steps(self) -> int:
        return len(self._action_history)

    @property
    def remaining_walkthrough(self) -> list[str]:
        return self._walkthrough[self._warm_steps:]

    @property
    def walkthrough_similarity(self) -> float:
        remaining = self.remaining_walkthrough
        if not remaining or not self._action_history:
            return 0.0
        matches = sum(
            1 for a, w in zip(self._action_history, remaining) if a == w
        )
        return matches / len(remaining)


def tale_env_factory() -> TaleEnv:
    return TaleEnv()
