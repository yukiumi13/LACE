from __future__ import annotations

import inspect
from typing import Optional

from transformers.utils import get_json_schema

from lace.eval.hotpotqa.protocol import answer_winner, thread_claim, thread_messages  # noqa: F401
from lace.eval.webshop.site import ShopSession
from lace.eval.webshop.store import store

MAX_ACTIONS = 15
LIMIT_REACHED = f"Action limit reached ({MAX_ACTIONS}). The shopping session is over; write your final message."
SESSION_OVER = "The shopping session is over (the order was placed); write your final message."


class ShopEnv:
    def __init__(self, store_dir: Optional[str] = None):
        self.store_dir = store_dir
        self.session: Optional[ShopSession] = None
        self.n_actions = 0

    def reset(self, **row) -> None:
        if self.store_dir is None:
            raise RuntimeError("ShopEnv has no store_dir")
        shop = store(self.store_dir)
        self.session = ShopSession(shop, shop.goal(int(row["gid"])))
        self.n_actions = 0
        return None

    @property
    def _purchase(self) -> Optional[dict]:
        return None if self.session is None else self.session.purchase

    @property
    def score(self) -> float:
        p = self._purchase
        return 0.0 if p is None else float(p["score"])

    def _gate(self) -> Optional[str]:
        if self.session.done:
            return SESSION_OVER
        if self.n_actions >= MAX_ACTIONS:
            return LIMIT_REACHED
        self.n_actions += 1
        return None

    def search(self, query: str):
        """Search the shop for products (only from the search page). Returns the first page of results.

        Args:
            query: The search keywords.
        """
        return self._gate() or self.session.search(query)

    def click(self, target: str):
        """Click a button, product id, or option value shown in brackets on the current page, e.g. "Buy Now".

        Args:
            target: The bracketed text to click, without the brackets.
        """
        return self._gate() or self.session.click(target)


def shop_tools(env: Optional[ShopEnv] = None) -> list:
    env = env or ShopEnv()
    return [m for name, m in inspect.getmembers(env, predicate=inspect.ismethod)
            if name not in ("reset", "get_reward") and not name.startswith("_")]


SHOP_TOOLS = [get_json_schema(m) for m in shop_tools()]
