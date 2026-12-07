import glob
import json
import os
from typing import Dict, List, Tuple

from lace.eval import sglang_backend

_SOURCES: Dict[str, Dict[tuple, Tuple[str, dict]]] = {}


def check_config(config) -> None:
    if config.backend != "sglang" or config.force_answer is None:
        raise ValueError("resume_source continues a free run under force-answer: "
                         "set backend=sglang and force_answer")
    if config.force_answer.label is not None:
        raise NotImplementedError("resume_source with a force_answer label prefix")
    if config.label_probs:
        raise NotImplementedError("label_probs on resumed rows: the stored threads carry no logprobs")
    if sglang_backend.ENGINES.get(config.model.model_type) != "LatticeEngine":
        raise NotImplementedError(f"resume_source continues lattice groups only, "
                                  f"model_type is {config.model.model_type!r}")


def _source_rows(source: str) -> Dict[tuple, Tuple[str, dict]]:
    if source not in _SOURCES:
        files = sorted(glob.glob(os.path.join(source, "**", "results.json"), recursive=True))
        if not files:
            raise FileNotFoundError(f"no results.json under {source}")
        rows = {}
        for path in files:
            with open(path) as f:
                for row in json.load(f):
                    key = tuple(row["prompts"])
                    if key in rows:
                        raise ValueError(f"question stored twice under {source}: {rows[key][0]} and {path}")
                    rows[key] = (path, row)
        _SOURCES[source] = rows
    return _SOURCES[source]


def _eos_ids(engine, pad: int) -> List[int]:
    other = [t for t in dict.fromkeys(engine.hf_stop["eos"]) if t != pad]
    if not other:
        raise ValueError(f"no stop id besides pad {pad}, stop set {engine.hf_stop['eos']}")
    return other


def generate(engine, tokenizer, prompts: List[str], config) -> Tuple[List[str], List[int], List[int], List[dict]]:
    N, B = config.num_threads, config.generate.max_new_tokens
    pad = tokenizer.pad_token_id
    eos_ids = _eos_ids(engine, pad)
    eos = eos_ids[0]
    force_ids = tokenizer(config.force_answer.text, add_special_tokens=False)["input_ids"]
    sampling = {k: getattr(config.generate, k) for k in sglang_backend.SAMPLING_KEYS}
    sampling["max_new_tokens"] = config.force_answer.max_tokens
    stored = _source_rows(config.resume_source)

    prompt_ids = tokenizer(prompts)["input_ids"]
    plans, groups, flags, where = [], [], [], []
    for q in range(len(prompts) // N):
        key = tuple(prompts[q * N:(q + 1) * N])
        if key not in stored:
            raise KeyError(f"question {q} of this batch is not in {config.resume_source} with the same prompts")
        path, row = stored[key]
        n = row["per_seq_tokens"]
        if len(row["completions"]) != N or max(n) > B:
            raise ValueError(f"{path}: {len(row['completions'])} threads, max {max(n)} tokens; "
                             f"this config runs {N} threads at budget {B}")
        hist = [tokenizer(c, add_special_tokens=False)["input_ids"] for c in row["completions"]]
        capped = [x == B for x in n]
        exact = all((len(h) == x) if c else (x - len(h) in (0, 1)) for h, x, c in zip(hist, n, capped))
        if len(eos_ids) > 1 and any(not c and x - len(h) == 1 for h, x, c in zip(hist, n, capped)):
            exact = False
        H = None
        if any(capped):
            H = min(min(len(h) for h, c in zip(hist, capped) if c), B)
            length = H + len(force_ids)
            rows = []
            for t in range(N):
                if capped[t]:
                    rows.append(prompt_ids[q * N + t] + hist[t][:H] + force_ids)
                else:
                    ended = hist[t] + [eos if n[t] - len(hist[t]) == 1 else pad]
                    rows.append(prompt_ids[q * N + t] + (ended + [pad] * length)[:length])
            groups.append(rows)
            flags.append([not c for c in capped])
            where.append(q)
        plans.append({"path": path, "row": row, "hist": hist, "exact": exact, "H": H})

    continued = {}
    if groups:
        outs = engine.generate_groups(groups, finished=flags, **sampling)
        flat = [o for group in outs for o in group]
        aborted = [o["meta_info"]["finish_reason"] for o in flat
                   if (o["meta_info"].get("finish_reason") or {}).get("type") == "abort"]
        if aborted:
            raise RuntimeError(f"sglang aborted {len(aborted)} of {len(flat)} threads: {aborted[0]}")
        for q, fin, out in zip(where, flags, outs):
            for t, (f, o) in enumerate(zip(fin, out)):
                if not f:
                    continued[(q, t)] = o["output_ids"]
                elif o["output_ids"]:
                    raise RuntimeError(f"a finished thread returned {len(o['output_ids'])} tokens")

    completions, per_seq_tokens, gen_steps, resume = [], [], [], []
    for q, plan in enumerate(plans):
        row, steps, forced = plan["row"], plan["row"]["gen_steps"], []
        for t in range(N):
            if (q, t) not in continued:
                completions.append(row["completions"][t])
                per_seq_tokens.append(row["per_seq_tokens"][t])
                continue
            ids = plan["hist"][t][:plan["H"]] + force_ids + continued[(q, t)]
            completions.append(tokenizer.decode(ids, skip_special_tokens=True))
            per_seq_tokens.append(sum(x != pad for x in ids))
            steps = max(steps, len(ids))
            forced.append(t)
        gen_steps.append(steps)
        resume.append({"source": plan["path"], "exact": plan["exact"], "history_tokens": plan["H"],
                       "forced_threads": forced, "source_per_seq_tokens": row["per_seq_tokens"]})
    return completions, per_seq_tokens, gen_steps, resume
