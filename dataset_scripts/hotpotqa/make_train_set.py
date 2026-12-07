import argparse
import json
import os

import numpy as np
import yaml

from make_subsets import IDS_DIR, _read

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PROMPTS = os.path.join(REPO, "configs", "prompts", "hotpotqa")
N_PROBE = 20


def _prompt(name: str):
    with open(os.path.join(PROMPTS, f"{name}.yaml")) as f:
        p = yaml.safe_load(f)
    return p["system_prompt"], p["users_template"]


def build(rows, prompt_name: str, num_threads: int):
    from lace.eval.hotpotqa.protocol import thread_messages

    system_prompt, users_template = _prompt(prompt_name)
    out = []
    for g, r in enumerate(rows):
        for t in range(num_threads):
            out.append({
                "prompt": thread_messages(system_prompt, users_template, r["question"], t, num_threads),
                "answer": r["answer"], "id": r["id"], "type": r["type"],
                "group_id": g, "thread_idx": t,
            })
    return out


def main():
    from datasets import Dataset, DatasetDict

    from lace.data import validate_grouped_dataset

    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=10000)
    ap.add_argument("--par-prompt", default="parallel")
    a = ap.parse_args()

    train = _read(a.src, "train")
    perm = np.random.RandomState(0).permutation(train.num_rows)
    with open(os.path.join(IDS_DIR, "probe20.json")) as f:
        probe = json.load(f)
    rows = train.take(perm[N_PROBE:N_PROBE + a.n]).to_pylist()
    if set(r["id"] for r in rows) & set(probe):
        raise RuntimeError("training questions overlap probe20")
    if [r["id"] for r in train.take(perm[:N_PROBE]).to_pylist()] != probe:
        raise RuntimeError("permutation does not reproduce probe20: source or seed changed")
    with open(os.path.join(IDS_DIR, f"train{a.n}.json"), "w") as f:
        json.dump([r["id"] for r in rows], f, indent=0)

    ds = Dataset.from_list(build(rows, a.par_prompt, 4))
    validate_grouped_dataset(ds, 4)
    DatasetDict({"train": ds}).save_to_disk(a.out)
    print("train", len(ds), "rows", {t: sum(r["type"] == t for r in rows) for t in ("bridge", "comparison")})


if __name__ == "__main__":
    main()
