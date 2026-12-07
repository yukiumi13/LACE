from __future__ import annotations

import argparse
import json
import os
from typing import List


TOP_K = 3
INDEX_META = "lace_meta.json"


def _stemmer():
    import Stemmer
    return Stemmer.Stemmer("english")


def _doc_text(title: str, text: str) -> str:
    return f"{title}\n{text}"


def render_passages(passages: List[dict]) -> str:
    return "\n\n".join(f"{p['title']}: {p['text']}" for p in passages)


class BM25Retriever:
    def __init__(self, index_dir: str):
        import bm25s
        import pyarrow.parquet as pq

        meta_path = os.path.join(index_dir, INDEX_META)
        if not os.path.exists(meta_path):
            raise FileNotFoundError(f"{meta_path} missing: build the index first (see module docstring)")
        with open(meta_path) as f:
            self.meta = json.load(f)
        self.model = bm25s.BM25.load(index_dir)
        corpus = os.path.normpath(os.path.join(index_dir, self.meta["corpus"]))
        table = pq.read_table(corpus, columns=["_id", "title", "text"])
        if table.num_rows != self.meta["num_docs"]:
            raise RuntimeError(f"corpus rows {table.num_rows} != indexed {self.meta['num_docs']}")
        self.ids = table.column("_id").to_pylist()
        self.titles = table.column("title").to_pylist()
        self.texts = table.column("text").to_pylist()
        self.stemmer = _stemmer()

    def search(self, queries: List[str], k: int = TOP_K) -> List[List[dict]]:
        import bm25s

        out: List[List[dict]] = [[] for _ in queries]
        toks = bm25s.tokenize([q or "" for q in queries], stopwords="en", stemmer=self.stemmer,
                              return_ids=False, show_progress=False)
        toks = [[t for t in q if t in self.model.vocab_dict] for q in toks]
        live = [i for i, q in enumerate(toks) if q]
        if not live:
            return out
        docs, scores = self.model.retrieve([toks[i] for i in live], k=k, show_progress=False,
                                           n_threads=1)
        for row, i in enumerate(live):
            for d, s in zip(docs[row], scores[row]):
                if s <= 0:
                    continue
                d = int(d)
                out[i].append({"_id": self.ids[d], "title": self.titles[d], "text": self.texts[d],
                               "score": float(s)})
        return out


def build(corpus: str, out: str) -> None:
    import bm25s
    import pyarrow.parquet as pq

    table = pq.read_table(corpus, columns=["title", "text"])
    titles = table.column("title").to_pylist()
    texts = table.column("text").to_pylist()
    docs = [_doc_text(t, x) for t, x in zip(titles, texts)]
    del table, titles, texts
    toks = bm25s.tokenize(docs, stopwords="en", stemmer=_stemmer(), show_progress=True)
    del docs
    model = bm25s.BM25(method="lucene", k1=1.5, b=0.75)
    model.index(toks, show_progress=True)
    os.makedirs(out, exist_ok=True)
    model.save(out)
    with open(os.path.join(out, INDEX_META), "w") as f:
        json.dump({"corpus": os.path.relpath(os.path.abspath(corpus), os.path.abspath(out)), "num_docs": int(model.scores["num_docs"]),
                   "method": "lucene", "k1": 1.5, "b": 0.75, "stopwords": "en",
                   "stemmer": "snowball-english", "doc_text": "title\\ntext",
                   "bm25s": bm25s.__version__}, f, indent=2)
    print(f"saved {model.scores['num_docs']} docs to {out}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--corpus", required=True)
    b.add_argument("--out", required=True)
    q = sub.add_parser("query")
    q.add_argument("--index", required=True)
    q.add_argument("queries", nargs="+")
    a = ap.parse_args()
    if a.cmd == "build":
        build(a.corpus, a.out)
    else:
        r = BM25Retriever(a.index)
        for qq, ps in zip(a.queries, r.search(a.queries)):
            print("##", qq)
            print(render_passages(ps))


if __name__ == "__main__":
    main()
