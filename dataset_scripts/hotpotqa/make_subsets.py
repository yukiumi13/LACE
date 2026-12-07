import argparse
import glob
import json
import os

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

IDS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ids")
COLUMNS = ["id", "question", "answer", "type", "level"]


def _read(src: str, split: str) -> pa.Table:
    files = sorted(glob.glob(os.path.join(src, f"{split}-*.parquet")))
    if not files:
        raise FileNotFoundError(f"no {split}-*.parquet under {src}")
    return pa.concat_tables([pq.read_table(f, columns=COLUMNS) for f in files])


def _select(table: pa.Table, rows) -> list:
    sub = table.take(pa.array(np.asarray(rows, dtype=np.int64))).to_pylist()
    return [{"id": r["id"], "question": r["question"], "ground_truth": r["answer"],
             "type": r["type"], "level": r["level"]} for r in sub]


def main():
    from datasets import Dataset, DatasetDict

    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    val = _read(a.src, "validation")
    train = _read(a.src, "train")
    if val.num_rows != 7405:
        raise RuntimeError(f"validation has {val.num_rows} rows, expected 7405 (revision 1908d6af)")
    perm_val = np.random.RandomState(0).permutation(val.num_rows)
    perm_train = np.random.RandomState(0).permutation(train.num_rows)
    splits = {
        "eval500": _select(val, perm_val[:500]),
        "smoke50": _select(val, perm_val[500:550]),
        "dev1000": _select(val, perm_val[550:1550]),
        "probe20": _select(train, perm_train[:20]),
    }
    os.makedirs(IDS_DIR, exist_ok=True)
    for name, rows in splits.items():
        with open(os.path.join(IDS_DIR, f"{name}.json"), "w") as f:
            json.dump([r["id"] for r in rows], f, indent=0)
    val_ids = [set(r["id"] for r in splits[k]) for k in ("eval500", "smoke50", "dev1000")]
    assert sum(map(len, val_ids)) == len(set().union(*val_ids)), "validation subsets overlap"
    DatasetDict({k: Dataset.from_list(v) for k, v in splits.items()}).save_to_disk(a.out)
    for k, v in splits.items():
        types = {t: sum(r["type"] == t for r in v) for t in ("bridge", "comparison")}
        print(k, len(v), types)


if __name__ == "__main__":
    main()
