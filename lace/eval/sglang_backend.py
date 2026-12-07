import functools
from typing import Dict, FrozenSet, List, Optional, Tuple

import torch
from transformers import PretrainedConfig

from lace.data.format_spec import SA_LABELS, label_token

ENGINES = {"parallel-qwen3-sdpa": "LatticeEngine", "parallel-llama-sdpa": "LatticeEngine",
           "qwen3": "PlainEngine", "llama": "PlainEngine"}
SAMPLING_KEYS = ("max_new_tokens", "do_sample", "temperature", "top_p", "top_k", "min_p", "repetition_penalty")
TOKENIZER_LOAD_KEYS = {"chat_template_path", "eos_token"}
HANDLED_CONFIG_KEYS = {"num_blocks", "architectures", "model_type"}


def check_config(config, model_cfg_class, model_cfg) -> None:
    if config.model.model_type not in ENGINES:
        raise NotImplementedError(f"no sglang engine for model_type {config.model.model_type!r}; "
                                  f"supported: {sorted(ENGINES)}")
    if config.peft_path or config.device_map is not None:
        raise NotImplementedError("the sglang backend loads a full checkpoint on one GPU "
                                  f"(peft_path={config.peft_path!r}, device_map={config.device_map!r})")
    load = config.load.model_dump() if config.load else {}
    model_load = {k: v for k, v in load.items() if k not in TOKENIZER_LOAD_KEYS and v is not None}
    if model_load:
        raise NotImplementedError(f"config.load changes HF model loading, sglang ignores it: {model_load}")
    extra = {k: v for k, v in config.generate.model_dump().items() if k not in SAMPLING_KEYS and v is not None}
    if extra:
        raise NotImplementedError(f"generate options the sglang backend does not pass: {extra}")
    if config.force_answer is not None and config.stop_on_best:
        raise NotImplementedError("force_answer and stop_on_best are separate stop modes")
    ckpt = model_cfg_class(**PretrainedConfig.get_config_dict(config.model_path)[0]).to_dict()
    merged = model_cfg.to_dict()
    diff = {k: (ckpt.get(k), merged.get(k)) for k in ckpt.keys() | merged.keys()
            if k not in HANDLED_CONFIG_KEYS and ckpt.get(k) != merged.get(k)}
    if diff:
        raise ValueError(f"the eval config changes the checkpoint's model config, which the sglang "
                         f"engine would not see ((config.json, eval) per key): {diff}")


def build_engine(config, tokenizer, device):
    from lace.model.sglang import engine as engines

    if device.type != "cuda":
        raise RuntimeError(f"the sglang backend needs a CUDA device, rank is on {device}")
    engine_class = getattr(engines, ENGINES[config.model.model_type])
    gpu = device.index if device.index is not None else torch.cuda.current_device()
    args = dict(config.sglang_args)
    if config.force_answer is not None and engine_class is engines.PlainEngine:
        if args.get("disable_overlap_schedule") is False:
            raise ValueError("force_answer needs disable_overlap_schedule on the plain engine")
        args["disable_overlap_schedule"] = True
    engine = engine_class(config.model_path, num_threads=config.num_threads, dtype=config.dtype,
                          base_gpu_id=gpu, **args)
    try:
        if engine.hf_stop["pad"] != tokenizer.pad_token_id:
            raise ValueError(f"generation pad {engine.hf_stop['pad']} != tokenizer pad {tokenizer.pad_token_id}")
        if engine.tokenizer_manager.tokenizer.eos_token_id != tokenizer.eos_token_id:
            raise NotImplementedError(f"tokenizer eos {tokenizer.eos_token_id} overrides the checkpoint's "
                                      f"{engine.tokenizer_manager.tokenizer.eos_token_id}")
    except Exception:
        engine.shutdown()
        raise
    return engine


@functools.lru_cache(maxsize=4)
def label_token_ids(tokenizer) -> Tuple[Dict[str, int], FrozenSet[int]]:
    split = {label: tokenizer(label_token(label), add_special_tokens=False)["input_ids"] for label in SA_LABELS}
    words = {label: ids[1] for label, ids in split.items() if len(ids) > 1 and tokenizer.decode(ids[1:2]) == label}
    if len({ids[0] for ids in split.values()}) != 1 or len(words) != len(SA_LABELS):
        raise ValueError(f"label probabilities need each label as <one prefix token><one label token>...; "
                         f"the tokenizer splits them {split}")
    prefix = tokenizer.decode(split[SA_LABELS[0]][:1])
    texts = tokenizer.batch_decode([[i] for i in range(len(tokenizer))], skip_special_tokens=False)
    return words, frozenset(i for i, t in enumerate(texts) if t.endswith(prefix))


def _label_logprobs(out: Dict, words: Dict[str, int], prefix_ends: FrozenSet[int],
                    force_after: Optional[int]) -> Optional[Dict]:
    ids = out["output_ids"]
    pos = next((j + 1 for j in range(len(ids) - 2, -1, -1) if ids[j] in prefix_ends), None)
    if pos is None:
        return None
    meta = out["meta_info"]
    sampled_logprob, sampled, _ = meta["output_token_logprobs"][pos]
    if sampled != ids[pos] and (force_after is None or pos < force_after):
        raise RuntimeError(f"output_token_logprobs[{pos}] is token {sampled}, output_ids has {ids[pos]}")
    at = {idx: val for val, idx, _ in meta["output_token_ids_logprobs"][pos]}
    return {**{label: at[w] for label, w in words.items()}, "pos": pos, "sampled_logprob": sampled_logprob}


def generate(engine, tokenizer, prompts: List[str], config) -> Tuple[List[str], List[int], List[int], Optional[List]]:
    N = config.num_threads
    ids = tokenizer(prompts)["input_ids"]
    groups = [ids[q * N:(q + 1) * N] for q in range(len(ids) // N)]
    sampling = {k: getattr(config.generate, k) for k in SAMPLING_KEYS}
    force = {}
    if config.force_answer is not None:
        fa = config.force_answer
        force_ids = tokenizer(fa.text, add_special_tokens=False)["input_ids"]
        force = {"force_after": sampling["max_new_tokens"], "force_ids": force_ids}
        sampling["max_new_tokens"] += len(force_ids) + fa.max_tokens
        if fa.label is not None:
            label_ids = tokenizer(fa.label.text, add_special_tokens=False)["input_ids"]
            force["force_label"] = {"ids": label_ids, "window": fa.max_tokens, "max_tokens": fa.label.max_tokens}
            sampling["max_new_tokens"] += len(label_ids) + fa.label.max_tokens + 1
    logprobs = {}
    if config.label_probs:
        words, prefix_ends = label_token_ids(tokenizer)
        logprobs = {"return_logprob": True, "token_ids_logprob": sorted(set(words.values()))}
    outs = engine.generate_groups(groups, **sampling, stop_on_best=config.stop_on_best, best_tag=config.best_tag,
                                  **force, **logprobs)
    flat = [o for group in outs for o in group]
    aborted = [o["meta_info"]["finish_reason"] for o in flat
               if (o["meta_info"].get("finish_reason") or {}).get("type") == "abort"]
    if aborted:
        raise RuntimeError(f"sglang aborted {len(aborted)} of {len(flat)} threads: {aborted[0]}")
    output_ids = [o["output_ids"] for o in flat]
    completions = tokenizer.batch_decode(output_ids, skip_special_tokens=True)
    pad = tokenizer.pad_token_id
    per_seq_tokens = [sum(t != pad for t in seq) for seq in output_ids]
    gen_steps = [max(len(o["output_ids"]) for o in group) for group in outs]
    label_logprobs = None
    if config.label_probs:
        label_logprobs = [_label_logprobs(o, words, prefix_ends, force.get("force_after")) for o in flat]
    return completions, per_seq_tokens, gen_steps, label_logprobs
