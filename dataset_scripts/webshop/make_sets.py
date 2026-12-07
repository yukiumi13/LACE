import argparse
import json
import os

import yaml

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PROMPTS = os.path.join(REPO, "configs", "prompts", "webshop")
IDS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ids")
EVAL_SETS = {"test500": ("test", 0, 500), "smoke50": ("dev", 500, 550)}
SELECT_SETS = {"dev1000": ("dev", 500, 1500)}


def _prompt(name: str):
    with open(os.path.join(PROMPTS, f"{name}.yaml")) as f:
        p = yaml.safe_load(f)
    return p["system_prompt"], p["users_template"]


def build(goals, prompt_name: str, num_threads: int):
    from lace.eval.webshop.protocol import thread_messages

    system_prompt, users_template = _prompt(prompt_name)
    out = []
    for g, goal in enumerate(goals):
        for t in range(num_threads):
            out.append({
                "prompt": thread_messages(system_prompt, users_template, goal["instruction_text"], t, num_threads),
                "gid": goal["gid"], "id": f"webshop-{goal['gid']}", "group_id": g, "thread_idx": t,
            })
    return out


def eval_set(goals, name: str, split: str, lo: int, hi: int):
    from datasets import Dataset

    sel = goals[lo:hi]
    if any(g["split"] != split for g in sel):
        raise RuntimeError(f"{name}: goals[{lo}:{hi}] are not all in split {split}")
    os.makedirs(IDS_DIR, exist_ok=True)
    with open(os.path.join(IDS_DIR, f"{name}.json"), "w") as f:
        json.dump([g["gid"] for g in sel], f, indent=0)
    return Dataset.from_list([{"id": f"webshop-{g['gid']}", "gid": g["gid"],
                               "question": g["instruction_text"], "ground_truth": g["asin"]} for g in sel])


def main():
    from datasets import Dataset, DatasetDict

    from lace.data import validate_grouped_dataset

    ap = argparse.ArgumentParser()
    ap.add_argument("--store", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--par-prompt", default="parallel")
    ap.add_argument("--eval-only", metavar="NAME", choices=sorted(SELECT_SETS), help="write only lace_eval_<NAME>")
    a = ap.parse_args()

    with open(os.path.join(a.store, "goals.json")) as f:
        goals = json.load(f)
    if [g["gid"] for g in goals] != list(range(len(goals))):
        raise RuntimeError("goals.json is not in gid order")
    if a.eval_only:
        out = os.path.join(a.out, f"lace_eval_{a.eval_only}")
        if os.path.exists(out):
            raise FileExistsError(out)
        ds = eval_set(goals, a.eval_only, *SELECT_SETS[a.eval_only])
        DatasetDict({a.eval_only: ds}).save_to_disk(out)
        print(a.eval_only, len(ds), "goals ->", out)
        return
    train = [g for g in goals if g["split"] == "train"]
    os.makedirs(IDS_DIR, exist_ok=True)

    evals = {name: eval_set(goals, name, *spec) for name, spec in EVAL_SETS.items()}
    DatasetDict(evals).save_to_disk(os.path.join(a.out, "lace_eval"))

    with open(os.path.join(IDS_DIR, "train.json"), "w") as f:
        json.dump([g["gid"] for g in train], f, indent=0)
    ds = Dataset.from_list(build(train, a.par_prompt, 4))
    validate_grouped_dataset(ds, 4)
    DatasetDict({"train": ds}).save_to_disk(os.path.join(a.out, "lace_train"))
    print("train", len(ds), "rows,", len(train), "goals, prompt", a.par_prompt)
    print({k: len(v) for k, v in evals.items()})


if __name__ == "__main__":
    main()
