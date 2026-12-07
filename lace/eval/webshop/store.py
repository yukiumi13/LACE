from __future__ import annotations

import functools
import json
import os
from typing import Dict, List

STORE_META = "store_meta.json"
SEARCH_RETURN_N = 50


class WebShopStore:
    def __init__(self, store_dir: str):
        import bm25s
        import pyarrow as pa
        import Stemmer

        meta_path = os.path.join(store_dir, STORE_META)
        if not os.path.exists(meta_path):
            raise FileNotFoundError(f"{meta_path} missing: build the store with dataset_scripts/webshop/prepare_store.py")
        with open(meta_path) as f:
            self.meta = json.load(f)
        self._mm = pa.memory_map(os.path.join(store_dir, "products.arrow"), "r")
        table = pa.ipc.open_file(self._mm).read_all()
        if table.num_rows != self.meta["num_products"]:
            raise RuntimeError(f"products.arrow has {table.num_rows} rows, store_meta says {self.meta['num_products']}")
        self.asins: List[str] = table.column("asin").to_pylist()
        self._row: Dict[str, int] = {a: i for i, a in enumerate(self.asins)}
        self._data = table.column("data")
        with open(os.path.join(store_dir, "goals.json")) as f:
            self.goals: List[dict] = json.load(f)
        if len(self.goals) != self.meta["num_goals"]:
            raise RuntimeError(f"goals.json has {len(self.goals)} goals, store_meta says {self.meta['num_goals']}")
        self.index = bm25s.BM25.load(os.path.join(store_dir, "bm25s"), mmap=True)
        if int(self.index.scores["num_docs"]) != len(self.asins):
            raise RuntimeError("bm25s index and products.arrow disagree on the number of products")
        self._bm25 = self.meta["bm25"]
        self._stemmer = Stemmer.Stemmer(self._bm25["stemmer"])

    def __contains__(self, asin: str) -> bool:
        return asin in self._row

    @functools.lru_cache(maxsize=1 << 16)
    def product(self, asin: str) -> dict:
        return json.loads(self._data[self._row[asin]].as_py())

    def goal(self, gid: int) -> dict:
        g = self.goals[gid]
        if g["gid"] != gid:
            raise RuntimeError(f"goals.json is out of order at gid {gid}")
        return g

    def search(self, queries: List[str], k: int = SEARCH_RETURN_N) -> List[List[str]]:
        import bm25s

        out: List[List[str]] = [[] for _ in queries]
        toks = bm25s.tokenize([q.lower() for q in queries], stopwords=self._bm25["stopwords"],
                              stemmer=self._stemmer, return_ids=False, show_progress=False)
        toks = [[t for t in q if t in self.index.vocab_dict] for q in toks]
        live = [i for i, q in enumerate(toks) if q]
        if not live:
            return out
        docs, scores = self.index.retrieve([toks[i] for i in live], k=min(k, len(self.asins)),
                                           show_progress=False, n_threads=1)
        for row, i in enumerate(live):
            out[i] = [self.asins[int(d)] for d, s in zip(docs[row], scores[row]) if s > 0]
        return out


_STORES: Dict[str, WebShopStore] = {}


def store(store_dir: str) -> WebShopStore:
    if store_dir not in _STORES:
        _STORES[store_dir] = WebShopStore(store_dir)
    return _STORES[store_dir]
