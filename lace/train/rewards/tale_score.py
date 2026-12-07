from pydantic import BaseModel, Field

from lace.utils.logger import init_log

logger = init_log(__name__)


class TaleScoreRewardConfig(BaseModel):
    weight: float = 1.0
    w_score: float = Field(1.0, description="Weight for normalized game score")
    w_efficiency: float = Field(0.2, description="Weight for step efficiency bonus")
    w_walkthrough: float = Field(0.3, description="Weight for walkthrough similarity")


class TaleScoreReward:
    def __init__(self, config: TaleScoreRewardConfig, **kwargs):
        self.cfg = config
        self.weight = config.weight
        self.w_score = config.w_score
        self.w_efficiency = config.w_efficiency
        self.w_walkthrough = config.w_walkthrough
        self.__name__ = "tale_score"

    def _per_env_reward(self, env) -> float:
        score = env.normalized_score

        if env._max_steps > 0 and env.model_steps > 0:
            efficiency = max(0.0, 1.0 - env.model_steps / env._max_steps)
        else:
            efficiency = 0.0

        wt_sim = env.walkthrough_similarity

        r = (self.w_score * score
             + self.w_efficiency * efficiency
             + self.w_walkthrough * wt_sim)
        return r

    def __call__(
        self,
        prompts: list,
        completions: list,
        environments=None,
        num_threads: int = 1,
        **kwargs,
    ) -> list[float]:
        if environments is None:
            raise RuntimeError("tale_score reads the games from trl's `environments` (train.environment: tale)")

        per_env = [self._per_env_reward(env) for env in environments]

        if num_threads == 1:
            return [r * self.weight for r in per_env]

        return [max(per_env[i:i + num_threads]) * self.weight for i in range(0, len(per_env), num_threads)]
