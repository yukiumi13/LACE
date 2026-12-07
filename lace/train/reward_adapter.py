from __future__ import annotations

import asyncio
from typing import Sequence

from lace.data.layout import check_prompt_signature_chunks
from lace.utils.logger import init_log

logger = init_log(__name__)


def _expand(group_rewards: Sequence, num_threads: int, n_rows: int, name: str) -> list:
    out = []
    for r in group_rewards:
        out.extend([r] * num_threads)
    if len(out) != n_rows:
        raise ValueError(
            f"reward '{name}' returned {len(group_rewards)} group rewards for {n_rows} rows "
            f"with num_threads={num_threads}: expected {n_rows // num_threads}."
        )
    return out


class GroupRewardAdapter:
    def __init__(self, fn, num_threads: int, num_generations: int | None = None):
        self.fn = fn
        self.num_threads = num_threads
        self.num_generations = num_generations
        self.__name__ = getattr(fn, "__name__", type(fn).__name__)
        if hasattr(fn, "weight"):
            self.weight = fn.weight

    def __call__(self, prompts=None, completions=None, completion_ids=None, **kwargs):
        kwargs.pop("num_threads", None)
        kwargs.pop("num_generations", None)
        check_prompt_signature_chunks(prompts, self.num_threads, what=f"reward '{self.__name__}'", columns=kwargs)
        group_rewards = self.fn(
            prompts=prompts,
            completions=completions,
            completion_ids=completion_ids,
            num_threads=self.num_threads,
            num_generations=self.num_generations,
            **kwargs,
        )
        return _expand(group_rewards, self.num_threads, len(completions), self.__name__)


class AsyncGroupRewardAdapter(GroupRewardAdapter):
    async def __call__(self, prompts=None, completions=None, completion_ids=None, **kwargs):
        kwargs.pop("num_threads", None)
        kwargs.pop("num_generations", None)
        check_prompt_signature_chunks(prompts, self.num_threads, what=f"reward '{self.__name__}'", columns=kwargs)
        group_rewards = await self.fn(
            prompts=prompts,
            completions=completions,
            completion_ids=completion_ids,
            num_threads=self.num_threads,
            num_generations=self.num_generations,
            **kwargs,
        )
        return _expand(group_rewards, self.num_threads, len(completions), self.__name__)


def adapt_reward_funcs(reward_funcs, num_threads: int, num_generations: int | None = None):
    import torch.nn as nn

    single = not isinstance(reward_funcs, (list, tuple))
    fns = [reward_funcs] if single else list(reward_funcs)
    out = []
    for fn in fns:
        if isinstance(fn, nn.Module) or isinstance(fn, GroupRewardAdapter):
            out.append(fn)
        elif asyncio.iscoroutinefunction(fn):
            out.append(AsyncGroupRewardAdapter(fn, num_threads, num_generations))
        else:
            out.append(GroupRewardAdapter(fn, num_threads, num_generations))
    return out[0] if single else out
