from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import time
from decimal import Decimal

PRICE_SEED = 0
GOAL_SHUFFLE_SEED = 233
PRICE_RANGE = [10.0 * i for i in range(1, 100)]
NO_PRICE_LIMIT = 1000000
SPLITS = (("test", 0, 500), ("dev", 500, 1500), ("train", 1500, None))
BM25 = {"method": "lucene", "k1": 0.9, "b": 0.4, "stopwords": "en", "stemmer": "english"}
NOUN_POS = ("PNOUN", "NOUN", "PROPN")


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_pricing(pricing) -> tuple[list[float], str]:
    if not pricing:
        return [100.0], "$100.0"
    prices = [float(Decimal(re.sub(r"[^\d.]", "", p))) for p in pricing.split("$")[1:]]
    if len(prices) == 1:
        return prices, f"${prices[0]}"
    return prices[:2], f"${prices[0]} to ${prices[1]}"


def clean_products(raw: list, attributes: dict, stats: dict) -> list[dict]:
    seen, out = set(), []
    for p in raw:
        asin = p["asin"]
        if asin == "nan" or len(asin) > 10:
            stats["skipped_bad_asin"] += 1
            continue
        if asin in seen:
            stats["skipped_duplicate"] += 1
            continue
        seen.add(asin)
        bullets = p["small_description"] if isinstance(p["small_description"], list) else [p["small_description"]]
        bullets = [b if isinstance(b, str) else "" for b in bullets]
        if not bullets:
            stats["no_bullet_points"] += 1
        desc = p["full_description"]
        if not isinstance(desc, str):
            stats["no_description"] += 1
            desc = ""
        pricing, price_tag = parse_pricing(p.get("pricing"))
        options = {}
        for name, contents in (p["customization_options"] or {}).items():
            if contents is None:
                continue
            options[name.lower()] = [c["value"].strip().replace("/", " | ").lower() for c in contents]
        attrs = attributes[asin]["attributes"] if asin in attributes and "attributes" in attributes[asin] \
            else ["DUMMY_ATTR"]
        out.append({
            "asin": asin,
            "name": p["name"],
            "Title": p["name"],
            "Description": desc,
            "BulletPoints": bullets,
            "Price": price_tag,
            "pricing": pricing,
            "options": options,
            "Attributes": attrs,
            "category": p["category"],
            "query": p["query"].lower().strip(),
            "product_category": p["product_category"],
        })
    return out


def freeze_prices(products: list[dict], rng: random.Random) -> None:
    for p in products:
        pr = p["pricing"]
        p["price"] = pr[0] if len(pr) == 1 else rng.uniform(*pr[:2])


def human_goals(products: list[dict], human: dict, rng: random.Random, stats: dict) -> list[dict]:
    goals = []
    for item in products:
        for ins in human.get(item["asin"], []):
            if len(ins["instruction_attributes"]) == 0:
                stats["skipped_goal_no_attributes"] += 1
                continue
            cands = [x for x in PRICE_RANGE if x > item["price"]][:4]
            if len(cands) >= 2:
                _, upper = sorted(rng.sample(cands, 2))
                price_text = f", and price lower than {upper:.2f} dollars"
            else:
                upper, price_text = NO_PRICE_LIMIT, ""
            goals.append({
                "asin": item["asin"],
                "instruction_text": ins["instruction"].strip(".") + price_text,
                "attributes": ins["instruction_attributes"],
                "goal_options": ins["instruction_options"],
                "price_upper": upper,
                "query": item["query"],
                "product_category": item["product_category"],
                "name_nouns": item["name_nouns"],
            })
    return goals


def name_nouns(products: list[dict], n_process: int) -> dict:
    import spacy

    nlp = spacy.load("en_core_web_sm", disable=["parser", "ner", "lemmatizer"])
    names = sorted({p["name"] for p in products})
    nouns = {}
    for name, doc in zip(names, nlp.pipe(names, n_process=n_process, batch_size=2000)):
        nouns[name] = [t.text.lower() for t in doc if t.pos_ in NOUN_POS]
    for p in products:
        p["name_nouns"] = nouns[p["name"]]
    return {"spacy": spacy.__version__, "model": nlp.meta["version"], "pipeline": nlp.pipe_names}


def search_doc(p: dict) -> str:
    option_text = ", and ".join(f"{name}: {', '.join(vals)}" for name, vals in p["options"].items())
    first_bullet = p["BulletPoints"][0] if p["BulletPoints"] else ""
    return " ".join([p["Title"], p["Description"], first_bullet, option_text]).lower()


def build_index(products: list[dict], out: str) -> str:
    import bm25s
    import Stemmer

    toks = bm25s.tokenize([search_doc(p) for p in products], stopwords=BM25["stopwords"],
                          stemmer=Stemmer.Stemmer(BM25["stemmer"]), show_progress=True)
    model = bm25s.BM25(method=BM25["method"], k1=BM25["k1"], b=BM25["b"])
    model.index(toks, show_progress=True)
    model.save(os.path.join(out, "bm25s"))
    return bm25s.__version__


def write_products(products: list[dict], path: str) -> None:
    import pyarrow as pa

    keep = ("Title", "Description", "BulletPoints", "Price", "price", "pricing", "options", "Attributes",
            "category", "query", "product_category", "name_nouns")
    schema = pa.schema([("asin", pa.string()), ("data", pa.large_string())])
    with pa.OSFile(path, "wb") as sink, pa.ipc.new_file(sink, schema) as writer:
        for s in range(0, len(products), 50000):
            chunk = products[s:s + 50000]
            writer.write_batch(pa.record_batch(
                [pa.array([p["asin"] for p in chunk], pa.string()),
                 pa.array([json.dumps({k: p[k] for k in keep}, ensure_ascii=False) for p in chunk],
                          pa.large_string())], schema=schema))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-process", type=int, default=32)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    files = {k: os.path.join(a.raw, k) for k in ("items_shuffle.json", "items_ins_v2.json", "items_human_ins.json")}
    stats = {k: 0 for k in ("skipped_bad_asin", "skipped_duplicate", "no_bullet_points", "no_description",
                            "skipped_goal_no_attributes")}

    log("sha256 of inputs")
    digests = {k: sha256(v) for k, v in files.items()}
    log("loading json")
    with open(files["items_ins_v2.json"]) as f:
        attributes = json.load(f)
    with open(files["items_human_ins.json"]) as f:
        human = json.load(f)
    with open(files["items_shuffle.json"]) as f:
        raw = json.load(f)
    log(f"{len(raw)} raw products")
    products = clean_products(raw, attributes, stats)
    del raw, attributes
    log(f"{len(products)} products after cleaning; {stats}")

    rng = random.Random(PRICE_SEED)
    freeze_prices(products, rng)
    log("spaCy name nouns")
    spacy_info = name_nouns(products, a.n_process)
    goals = human_goals(products, human, rng, stats)
    random.Random(GOAL_SHUFFLE_SEED).shuffle(goals)
    for i, g in enumerate(goals):
        g["gid"] = i
        g["split"] = next(name for name, lo, hi in SPLITS if i >= lo and (hi is None or i < hi))
    with open(os.path.join(a.out, "goals.json"), "w") as f:
        json.dump(goals, f, ensure_ascii=False)
    log(f"{len(goals)} goals")

    log("writing products.arrow")
    write_products(products, os.path.join(a.out, "products.arrow"))
    log("bm25s index")
    bm25s_version = build_index(products, a.out)

    meta = {
        "num_products": len(products), "num_goals": len(goals),
        "splits": {name: [lo, hi if hi is not None else len(goals)] for name, lo, hi in SPLITS},
        "price_seed": PRICE_SEED, "goal_shuffle_seed": GOAL_SHUFFLE_SEED,
        "bm25": BM25, "bm25s": bm25s_version, "spacy": spacy_info,
        "stats": stats, "inputs_sha256": digests,
        "built": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    with open(os.path.join(a.out, "store_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    log(f"done: {json.dumps(meta)}")


if __name__ == "__main__":
    main()
