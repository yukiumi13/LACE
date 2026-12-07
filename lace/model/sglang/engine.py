import contextlib
import functools
import json
import os
import uuid
from typing import Dict, List, Optional, Sequence

from sglang.srt.entrypoints.engine import Engine
from transformers import AutoConfig, GenerationConfig, PretrainedConfig

import lace.model  # noqa: F401
from lace.eval.base import BestTagStoppingCriteria
from lace.model.sglang.scheduler import TAG, run_lattice_scheduler_process, run_plain_scheduler_process

_COMMON_FIXED_ARGS = {
    "tp_size": 1,
    "sampling_backend": "flashinfer",
}
_LATTICE_FIXED_ARGS = {
    **_COMMON_FIXED_ARGS,
    "disable_radix_cache": True,
    "chunked_prefill_size": -1,
    "disable_overlap_schedule": True,
    "schedule_policy": "fcfs",
}

_LAUNCHER_WORLD_ENV = ("RANK", "WORLD_SIZE", "LOCAL_RANK", "LOCAL_WORLD_SIZE", "GROUP_RANK", "GROUP_WORLD_SIZE",
                       "ROLE_RANK", "ROLE_WORLD_SIZE", "ROLE_NAME", "MASTER_ADDR", "MASTER_PORT")

_GRAPH_GROUPS = (1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128)


class _EvalEngine(Engine):
    fixed_args: Dict = {}

    def __init__(self, model_path: str, num_threads: int, config_overrides: Dict,
                 stop_token_ids: Sequence[int] = None, **kwargs):
        self.stop_token_ids = None if stop_token_ids is None else tuple(sorted(set(stop_token_ids)))
        if self.stop_token_ids is not None:
            self.run_scheduler_process_func = functools.partial(type(self).run_scheduler_process_func,
                                                                stop_token_ids=self.stop_token_ids)
        clash = {k: kwargs[k] for k in self.fixed_args if k in kwargs and kwargs[k] != self.fixed_args[k]}
        if clash:
            raise ValueError(f"{type(self).__name__} fixes {self.fixed_args}; got {clash}")
        if "json_model_override_args" in kwargs:
            raise ValueError("json_model_override_args is set by the engine (num_blocks, rope_theta)")
        overrides = {**config_overrides, "rope_theta": _rope_theta(model_path)}
        self.num_threads = num_threads
        self.hf_stop = _hf_generate_special_tokens(model_path)
        with _outside_launcher_world():
            super().__init__(model_path=model_path, json_model_override_args=json.dumps(overrides),
                             **{**kwargs, **self.fixed_args})
        self._check_stop_tokens()

    def _check_stop_tokens(self) -> None:
        tm = self.tokenizer_manager
        if self.stop_token_ids is not None:
            if tm.tokenizer.eos_token_id not in self.stop_token_ids:
                raise ValueError(f"sglang always stops on the tokenizer eos {tm.tokenizer.eos_token_id}, outside "
                                 f"the requested stop set {list(self.stop_token_ids)}")
            return
        sglang_eos = set(tm.model_config.hf_eos_token_id or ()) | {tm.tokenizer.eos_token_id}
        sglang_eos |= set(getattr(tm.tokenizer, "additional_stop_token_ids", None) or ())
        if sglang_eos != set(self.hf_stop["eos"]):
            raise ValueError(f"sglang would stop on {sorted(sglang_eos)}, HF generate on {self.hf_stop['eos']}")

    def update_weights(self, named_tensors: List) -> None:
        success, message = self.update_weights_from_tensor(named_tensors, flush_cache=True)
        if not success:
            raise RuntimeError(f"sglang weight update failed: {message}")

    def _force_tag(self, max_new_tokens: int, force_after, force_ids, stop_on_best: bool,
                   force_label: Dict = None) -> Optional[Dict]:
        if force_after is None:
            if force_ids or force_label is not None:
                raise ValueError("force_ids / force_label without force_after")
            return None
        if not force_ids:
            raise ValueError("force_after without force_ids")
        if stop_on_best:
            raise NotImplementedError("forced tokens with stop_on_best: the group stop would see forced text")
        if force_after < 1 or max_new_tokens < force_after + len(force_ids):
            raise ValueError(f"force_after={force_after} with {len(force_ids)} forced tokens does not fit "
                             f"max_new_tokens={max_new_tokens}")
        force = {"after": int(force_after), "ids": [int(t) for t in force_ids]}
        if force_label is not None:
            force["label"] = self._label_tag(max_new_tokens, force, force_label)
        return force

    def _label_tag(self, max_new_tokens: int, force: Dict, force_label: Dict) -> Dict:
        if set(force_label) != {"ids", "window", "max_tokens"}:
            raise ValueError(f"force_label takes ids, window, max_tokens; got {sorted(force_label)}")
        ids, window, budget = [int(t) for t in force_label["ids"]], int(force_label["window"]), int(force_label["max_tokens"])
        if not ids or window < 1 or budget < 1:
            raise ValueError(f"force_label needs label ids, window >= 1 and max_tokens >= 1: {force_label}")
        need = force["after"] + len(force["ids"]) + window + len(ids) + budget + 1
        if max_new_tokens < need:
            raise ValueError(f"max_new_tokens={max_new_tokens} cannot hold the forced answer window and label "
                             f"({need} tokens)")
        tokenizer = self.tokenizer_manager.tokenizer
        text = tokenizer.decode(force["ids"])
        return {"ids": ids, "window": window, "max_tokens": budget, "eos": int(tokenizer.eos_token_id),
                "depth": text.count("{") - text.count("}"), "events": self._events(tokenizer)}

    def _events(self, tokenizer) -> List[List]:
        if getattr(self, "_brace_newline", None) is None:
            self._brace_newline = _brace_newline_events(tokenizer)
        return self._brace_newline

    def _check_group_sizes(self, groups: Sequence[Sequence[List[int]]]) -> None:
        for g, prompts in enumerate(groups):
            if len(prompts) != self.num_threads:
                raise ValueError(f"group {g} has {len(prompts)} prompts, engine serves {self.num_threads} threads")


class LatticeEngine(_EvalEngine):
    run_scheduler_process_func = staticmethod(run_lattice_scheduler_process)
    fixed_args = _LATTICE_FIXED_ARGS

    def __init__(self, model_path: str, num_threads: int, max_running_groups: int = None,
                 tie_word_embeddings: bool = None, **kwargs):
        overrides = {"num_blocks": num_threads}
        if tie_word_embeddings is not None:
            overrides["tie_word_embeddings"] = tie_word_embeddings
        if max_running_groups is None:
            max_running_groups = max(1, 256 // num_threads)
        graph_groups = [g for g in _GRAPH_GROUPS if g < max_running_groups] + [max_running_groups]
        kwargs = {
            "max_prefill_tokens": 65536,
            "mem_fraction_static": 0.8,
            "max_running_requests": num_threads * max_running_groups,
            "cuda_graph_bs": [num_threads * g for g in graph_groups],
            **kwargs,
        }
        super().__init__(model_path, num_threads, overrides, **kwargs)

    def generate_groups(
        self,
        groups: Sequence[Sequence[List[int]]],
        *,
        max_new_tokens: int,
        do_sample: bool,
        temperature: float,
        top_p: float,
        top_k: int,
        min_p: float,
        repetition_penalty: float = 1.0,
        stop_on_best: bool = False,
        best_tag: str = "[[best]]",
        stop_strings: Sequence[str] = None,
        return_logprob: bool = False,
        token_ids_logprob: Sequence[int] = None,
        force_after: int = None,
        force_ids: Sequence[int] = (),
        force_label: Dict = None,
        finished: Sequence[Sequence[bool]] = None,
    ) -> List[List[Dict]]:
        N = self.num_threads
        self._check_group_sizes(groups)
        force = self._force_tag(max_new_tokens, force_after, force_ids, stop_on_best, force_label)
        if finished is not None:
            if stop_on_best:
                raise NotImplementedError("resumed threads with stop_on_best: the group stop would not see a "
                                          "claim inside the stored tokens")
            if [len(f) for f in finished] != [len(p) for p in groups]:
                raise ValueError("finished must hold one flag per thread of every group")
            dead = [g for g, f in enumerate(finished) if all(f)]
            if dead:
                raise ValueError(f"groups {dead[:5]} have no live thread to resume")
        tokenizer = self.tokenizer_manager.tokenizer
        best_patterns = None
        if stop_on_best:
            criteria = BestTagStoppingCriteria(eos_token_id=tokenizer.eos_token_id, num_threads=N,
                                               tokenizer=tokenizer, best_tag=best_tag)
            best_patterns = [p + [criteria.eos_token_id] for p in criteria.best_patterns]
        sampling = _sampling_params(max_new_tokens, do_sample, temperature, top_p, top_k, min_p,
                                    repetition_penalty, stop_strings)

        batch = uuid.uuid4().hex
        input_ids, params = [], []
        for g, prompts in enumerate(groups):
            if len({len(ids) for ids in prompts}) != 1:
                raise ValueError(f"group {g} prompts differ in length: {[len(ids) for ids in prompts]}")
            for t, ids in enumerate(prompts):
                tag = {"group": f"{batch}-{g}", "thread": t, "num_threads": N,
                       "pad_id": self.hf_stop["pad"], "best_patterns": best_patterns, "force": force,
                       "finished": finished is not None and bool(finished[g][t])}
                input_ids.append(list(ids))
                params.append({**sampling, "custom_params": {TAG: tag}})
        outs = self.generate(input_ids=input_ids, sampling_params=params, return_logprob=return_logprob,
                             token_ids_logprob=_token_ids(token_ids_logprob, return_logprob))
        return [outs[g * N:(g + 1) * N] for g in range(len(groups))]


class PlainEngine(_EvalEngine):
    run_scheduler_process_func = staticmethod(run_plain_scheduler_process)
    fixed_args = _COMMON_FIXED_ARGS

    def __init__(self, model_path: str, num_threads: int, tie_word_embeddings: bool = None, **kwargs):
        if tie_word_embeddings is None:
            tie_word_embeddings = _hf_ties_embeddings(model_path)
        super().__init__(model_path, num_threads, {"tie_word_embeddings": tie_word_embeddings}, **kwargs)

    def generate_groups(
        self,
        groups: Sequence[Sequence[List[int]]],
        *,
        max_new_tokens: int,
        do_sample: bool,
        temperature: float,
        top_p: float,
        top_k: int,
        min_p: float,
        repetition_penalty: float = 1.0,
        stop_on_best: bool = False,
        best_tag: str = "[[best]]",
        stop_strings: Sequence[str] = None,
        return_logprob: bool = False,
        token_ids_logprob: Sequence[int] = None,
        force_after: int = None,
        force_ids: Sequence[int] = (),
        force_label: Dict = None,
    ) -> List[List[Dict]]:
        if stop_on_best:
            raise NotImplementedError("PlainEngine runs stop_on_best=False only")
        N = self.num_threads
        self._check_group_sizes(groups)
        sampling = _sampling_params(max_new_tokens, do_sample, temperature, top_p, top_k, min_p,
                                    repetition_penalty, stop_strings)
        force = self._force_tag(max_new_tokens, force_after, force_ids, stop_on_best, force_label)
        if force is not None:
            if not self.server_args.disable_overlap_schedule:
                raise ValueError("forced tokens need the plain engine started with disable_overlap_schedule=True")
            sampling = {**sampling, "custom_params": {TAG: {"force": force}}}
        input_ids = [list(ids) for prompts in groups for ids in prompts]
        outs = self.generate(input_ids=input_ids, sampling_params=sampling, return_logprob=return_logprob,
                             token_ids_logprob=_token_ids(token_ids_logprob, return_logprob))
        return [outs[g * N:(g + 1) * N] for g in range(len(groups))]


def _token_ids(token_ids_logprob, return_logprob: bool) -> Optional[List[int]]:
    if not token_ids_logprob:
        return None
    if not return_logprob:
        raise ValueError("token_ids_logprob needs return_logprob=True")
    return [int(t) for t in token_ids_logprob]


def _brace_newline_events(tokenizer) -> List[List]:
    texts = tokenizer.batch_decode([[i] for i in range(len(tokenizer))], skip_special_tokens=False)
    events = [[i, "".join(c for c in t if c in "{}\n")] for i, t in enumerate(texts)]
    return [e for e in events if e[1]]


def _sampling_params(max_new_tokens, do_sample, temperature, top_p, top_k, min_p, repetition_penalty,
                     stop_strings=None) -> Dict:
    params = {
        "max_new_tokens": max_new_tokens,
        "temperature": temperature if do_sample else 0.0,
        "top_p": top_p if do_sample else 1.0,
        "top_k": top_k if do_sample else -1,
        "min_p": min_p if do_sample else 0.0,
        "repetition_penalty": repetition_penalty,
        "skip_special_tokens": True,
    }
    if stop_strings:
        params["stop"] = list(stop_strings)
    return params


@contextlib.contextmanager
def _outside_launcher_world():
    saved = {k: os.environ.pop(k) for k in list(os.environ)
             if k in _LAUNCHER_WORLD_ENV or k.startswith("TORCHELASTIC_")}
    try:
        yield
    finally:
        os.environ.update(saved)


def _rope_theta(model_path: str) -> float:
    cfg, _ = PretrainedConfig.get_config_dict(model_path)
    theta = (cfg.get("rope_parameters") or {}).get("rope_theta", cfg.get("rope_theta"))
    if theta is None:
        raise ValueError(f"{model_path}/config.json has no rope_theta")
    return theta


def _hf_ties_embeddings(model_path: str) -> bool:
    if not AutoConfig.from_pretrained(model_path).get_text_config().tie_word_embeddings:
        return False
    index = os.path.join(model_path, "model.safetensors.index.json")
    single = os.path.join(model_path, "model.safetensors")
    if os.path.exists(index):
        with open(index) as f:
            keys = json.load(f)["weight_map"]
    elif os.path.exists(single):
        from safetensors import safe_open

        with safe_open(single, framework="pt") as f:
            keys = set(f.keys())
    else:
        raise FileNotFoundError(f"{model_path} has no model.safetensors(.index.json) to read lm_head from")
    return "lm_head.weight" not in keys


def _hf_generate_special_tokens(model_path: str) -> Dict:
    from transformers import AutoTokenizer

    try:
        gen = GenerationConfig.from_pretrained(model_path)
    except OSError:
        gen = GenerationConfig.from_model_config(AutoConfig.from_pretrained(model_path))
    eos = gen.eos_token_id
    eos = [] if eos is None else ([eos] if isinstance(eos, int) else list(eos))
    tok_eos = AutoTokenizer.from_pretrained(model_path).eos_token_id
    if tok_eos is not None and tok_eos not in eos:
        eos = eos + [tok_eos]
    pad = gen.pad_token_id if gen.pad_token_id is not None else eos[0]
    return {"eos": eos, "pad": pad}
