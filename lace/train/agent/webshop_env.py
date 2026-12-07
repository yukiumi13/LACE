from __future__ import annotations

import functools
import os

from lace.eval.webshop.protocol import ShopEnv
from lace.eval.webshop.store import STORE_META


def webshop_env_factory(store_dir: str):
    if not os.path.exists(os.path.join(store_dir, STORE_META)):
        raise FileNotFoundError(f"WebShop store not found at {store_dir} ({STORE_META} missing)")
    return functools.partial(ShopEnv, store_dir)
