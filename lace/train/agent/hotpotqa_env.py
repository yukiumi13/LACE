from __future__ import annotations

import functools
import os

from lace.eval.hotpotqa.protocol import SearchEnv
from lace.eval.hotpotqa.retrieval import INDEX_META


def hotpotqa_env_factory(index_dir: str):
    if not os.path.exists(os.path.join(index_dir, INDEX_META)):
        raise FileNotFoundError(f"HotPotQA BM25 index not found at {index_dir} ({INDEX_META} missing)")
    return functools.partial(SearchEnv, index_dir)
