from __future__ import annotations

from typing import Dict, List, Optional, Tuple

from transformers.utils import get_json_schema

from lace.eval.hotpotqa.retrieval import TOP_K, BM25Retriever, render_passages
from lace.eval.scoring import claim_position

MAX_SEARCHES = 4
NO_RESULTS = "No results."
LIMIT_REACHED = f"Search limit reached ({MAX_SEARCHES}). Answer now."

_RETRIEVERS: Dict[str, BM25Retriever] = {}


def retriever(index_dir: str) -> BM25Retriever:
    if index_dir not in _RETRIEVERS:
        _RETRIEVERS[index_dir] = BM25Retriever(index_dir)
    return _RETRIEVERS[index_dir]


class SearchEnv:
    def __init__(self, index_dir: Optional[str] = None):
        self.index_dir = index_dir
        self.n_searches = 0

    def reset(self, **row) -> None:
        self.n_searches = 0
        return None

    def search(self, query: str):
        """Search Wikipedia (2017 article abstracts) with BM25 and return the top 3 passages.

        Args:
            query: The search query.
        """
        if self.n_searches >= MAX_SEARCHES:
            return LIMIT_REACHED
        self.n_searches += 1
        if self.index_dir is None:
            raise RuntimeError("SearchEnv has no index_dir")
        hits = retriever(self.index_dir).search([query], k=TOP_K)[0]
        return render_passages(hits) if hits else NO_RESULTS


SEARCH_TOOL = get_json_schema(SearchEnv().search)


def thread_messages(system_prompt: str, users_template: str, question: str, path_index: int,
                    num_items: int) -> List[Dict[str, str]]:
    return [
        {"role": "system", "content": system_prompt.format(path_index=path_index, num_items=num_items)},
        {"role": "user", "content": users_template.format(question=question, path_index=path_index,
                                                           num_items=num_items)},
    ]


def thread_claim(answer_text: str, answer_round: int, tokenizer, tag: str) -> Optional[Tuple[int, int, int]]:
    pos = claim_position(answer_text, tokenizer, tag)
    return None if pos is None else (answer_round, pos[0], pos[1])


def answer_winner(claims: List[Optional[Tuple[int, int]]]) -> Optional[int]:
    keyed = [(c[0], c[1], t) for t, c in enumerate(claims) if c is not None]
    return min(keyed)[2] if keyed else None
