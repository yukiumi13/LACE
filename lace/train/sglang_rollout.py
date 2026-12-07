import contextlib
from typing import Dict, List, Optional

import torch

from lace.model.config import ParallelQwen3SDPAConfig
from lace.model.lattice_llama import ParallelLlamaSDPAConfig

LATTICE_MODEL_TYPES = (ParallelQwen3SDPAConfig.model_type, ParallelLlamaSDPAConfig.model_type)
PLAIN_MODEL_TYPES = ("qwen3", "llama")

SAMPLING_KEYS = ("max_new_tokens", "temperature", "top_p", "top_k", "min_p", "repetition_penalty", "stop_strings")

NCCL_PORT_BASE = 21100
EPHEMERAL_PORT_RANGE = "/proc/sys/net/ipv4/ip_local_port_range"

_RANK_ARGS = ("base_gpu_id", "random_seed", "nccl_port", "dtype", "stop_token_ids", "tie_word_embeddings",
              "num_threads")


def check_sglang_rollout_config(config, *, environment: bool) -> None:
    bad = {"environment_factory": "set"} if environment else {}
    extra = sorted(set(config.generation_kwargs or {}) - set(SAMPLING_KEYS))
    if extra:
        bad["generation_kwargs"] = extra
    if ((config.generation_kwargs or {}).get("stop_strings") and config.vllm_importance_sampling_correction
            and config.vllm_importance_sampling_mode.startswith("sequence")):
        bad["vllm_importance_sampling_mode"] = config.vllm_importance_sampling_mode
    if bad:
        raise NotImplementedError(f"settings the sglang rollout does not reproduce: {bad}")


def resolve_sampling(*, max_completion_length, temperature, top_p, top_k, min_p, repetition_penalty,
                     generation_kwargs: Optional[Dict]) -> Dict:
    params = {"max_new_tokens": max_completion_length, "temperature": temperature, "top_p": top_p,
              "top_k": top_k, "min_p": min_p, "repetition_penalty": repetition_penalty}
    extra = sorted(set(generation_kwargs or {}) - set(SAMPLING_KEYS))
    if extra:
        raise NotImplementedError(f"generation_kwargs the sglang rollout does not reproduce: {extra}")
    params.update(generation_kwargs or {})
    return params


def engine_sampling(params: Dict) -> Dict:
    return {
        "max_new_tokens": params["max_new_tokens"],
        "do_sample": True,
        "temperature": params["temperature"],
        "top_p": 1.0 if params["top_p"] is None else params["top_p"],
        "top_k": params["top_k"] if params["top_k"] else -1,
        "min_p": params["min_p"] or 0.0,
        "repetition_penalty": 1.0 if params["repetition_penalty"] is None else params["repetition_penalty"],
        "stop_strings": list(params.get("stop_strings") or ()),
    }


def build_engine(model_path: str, *, lattice: bool, num_threads: int, engine_args: Dict, **rank_args):
    from lace.model.sglang.engine import LatticeEngine, PlainEngine

    engine = LatticeEngine if lattice else PlainEngine
    return engine(model_path, num_threads=num_threads, **rank_args, **engine_args)


def rank_nccl_port(local_rank: int) -> int:
    port = NCCL_PORT_BASE + local_rank
    with open(EPHEMERAL_PORT_RANGE) as f:
        lo, hi = map(int, f.read().split())
    if lo <= port <= hi:
        raise RuntimeError(f"nccl_port {port} lies in this host's ephemeral port range {lo}-{hi} "
                           f"({EPHEMERAL_PORT_RANGE}): another socket can take it first")
    return port


class SglangGeneration:
    def __init__(self, model, accelerator, processing_class, *, mode, structured_outputs_regex,
                 tensor_parallel_size, enable_sleep_mode, repetition_penalty, temperature, top_p, top_k,
                 min_p, max_completion_length, logprobs, generation_kwargs, engine_args: Dict, seed: int,
                 num_threads: int,
                 server_base_url=None, server_host=None, server_port=None, server_timeout=None,
                 group_port=None, gpu_memory_utilization=None, max_model_length=None, max_num_seqs=None,
                 model_impl=None, trust_remote_code=None):
        unsupported = {"mode": (mode, "colocate"), "tensor_parallel_size": (tensor_parallel_size, 1),
                       "enable_sleep_mode": (enable_sleep_mode, False),
                       "structured_outputs_regex": (structured_outputs_regex, None),
                       "logprobs": (logprobs, 0)}
        bad = {k: got for k, (got, want) in unsupported.items() if got != want}
        if bad:
            raise NotImplementedError(f"the sglang rollout runs colocated TP 1 without sleep mode: {bad}")
        _check_sharding(accelerator)
        if getattr(model, "peft_config", None):
            raise NotImplementedError("the sglang rollout pushes full weights; PEFT models are not supported")
        model_type = model.config.model_type
        lattice = model_type in LATTICE_MODEL_TYPES
        if not lattice and model_type not in PLAIN_MODEL_TYPES:
            raise NotImplementedError(f"the sglang rollout serves lattice checkpoints and plain "
                                      f"{'/'.join(PLAIN_MODEL_TYPES)}, got model_type {model_type!r}")
        if lattice and model.config.num_blocks != num_threads:
            raise ValueError(f"lattice model num_blocks={model.config.num_blocks} != num_threads={num_threads}")
        clash = sorted(set(engine_args) & set(_RANK_ARGS))
        if clash:
            raise ValueError(f"sglang_args may not set {clash}: the rollout sets them per rank")
        if "mem_fraction_static" not in engine_args:
            raise ValueError("sglang_args.mem_fraction_static is required: the engine shares the GPU "
                             "with training and sglang's automatic size assumes it has the GPU alone")

        self.model = model
        self.num_threads = num_threads
        self.pad_token_id = processing_class.pad_token_id
        self._staging = None
        self._staging_buffer = None
        self._staging_numel = None
        self.sampling = engine_sampling(resolve_sampling(
            max_completion_length=max_completion_length, temperature=temperature, top_p=top_p, top_k=top_k,
            min_p=min_p, repetition_penalty=repetition_penalty, generation_kwargs=generation_kwargs))
        tokenizer = processing_class
        device = accelerator.device
        self.engine = build_engine(
            model.name_or_path, lattice=lattice, num_threads=num_threads,
            engine_args={"log_level": "warning", **engine_args},
            base_gpu_id=device.index if device.index is not None else 0,
            random_seed=seed + accelerator.process_index,
            nccl_port=rank_nccl_port(accelerator.local_process_index),
            dtype=str(model.dtype).removeprefix("torch."),
            stop_token_ids=[tokenizer.eos_token_id],
            tie_word_embeddings=model.get_output_embeddings().weight is model.get_input_embeddings().weight,
        )
        try:
            engine_tok = self.engine.tokenizer_manager.tokenizer
            if (engine_tok.eos_token_id, engine_tok.pad_token_id) != (tokenizer.eos_token_id, tokenizer.pad_token_id):
                raise ValueError(f"engine tokenizer eos/pad {(engine_tok.eos_token_id, engine_tok.pad_token_id)} "
                                 f"!= trainer's {(tokenizer.eos_token_id, tokenizer.pad_token_id)}")
            if lattice and self.engine.hf_stop["pad"] != tokenizer.pad_token_id:
                raise ValueError(f"engine zombie pad {self.engine.hf_stop['pad']} != trainer's pad "
                                 f"{tokenizer.pad_token_id}")
        except Exception:
            self.engine.shutdown()
            raise

    def sync_weights(self) -> None:
        named = [(name, p.data) for name, p in self.model.named_parameters()]
        named = self._push_tensors(named)
        if named and named[0][1].is_cuda:
            torch.cuda.current_stream().synchronize()
        self.engine.update_weights(named)
        del named
        self._release_staging()

    def _push_tensors(self, named):
        if self._staging is None:
            cuda = [t for _, t in named if t.is_cuda]
            self._staging = bool(cuda) and any(_expandable_segments(cuda))
        if not self._staging:
            return named
        torch.cuda.empty_cache()
        self._staging_buffer = _staging_buffer(named)
        out, offset = [], 0
        for name, t in named:
            view = self._staging_buffer[offset:offset + t.numel()].view(t.shape)
            view.copy_(t)
            out.append((name, view))
            offset += t.numel()
        if self._staging_numel is None:
            self._staging_numel = offset
        elif offset != self._staging_numel:
            raise RuntimeError(f"parameter set changed after the first push: {offset} != {self._staging_numel} elements")
        return out

    def _release_staging(self) -> None:
        if self._staging_buffer is None:
            return
        self._staging_buffer = None
        torch.cuda.ipc_collect()
        torch.cuda.empty_cache()

    def generate(self, prompts: List[List[int]], images, num_generations: int, profiler=None):
        if images is not None and any(img is not None for img in images):
            raise NotImplementedError("the sglang rollout is text-only")
        T = self.num_threads
        if len(prompts) % T:
            raise ValueError(f"{len(prompts)} rollout rows are not whole groups of {T} threads")
        groups = [[list(ids) for ids in prompts[i:i + T]] for i in range(0, len(prompts), T)]
        with profiler or contextlib.nullcontext():
            outs = self.engine.generate_groups(groups, **self.sampling, return_logprob=True)
        completion_ids, logprobs = [], []
        for out in (o for group in outs for o in group):
            meta = out["meta_info"]
            reason = meta.get("finish_reason") or {}
            if reason.get("type") not in ("stop", "length"):
                raise RuntimeError(f"sglang ended a rollout with {reason}")
            ids = list(out["output_ids"])
            token_logprobs = meta["output_token_logprobs"][:len(ids)]
            if [t for _, t, _ in token_logprobs] != ids:
                raise RuntimeError("sglang logprobs do not line up with the output ids")
            lps = [[lp] for lp, _, _ in token_logprobs]
            if isinstance(reason.get("matched"), str):
                ids.append(self.pad_token_id)
                lps.append([0.0])
            completion_ids.append(ids)
            logprobs.append(lps)
        return prompts, completion_ids, logprobs, None


def _staging_buffer(named) -> torch.Tensor:
    dtypes = {t.dtype for _, t in named}
    if len(dtypes) != 1:
        raise NotImplementedError(f"the staging buffer holds one dtype, parameters have {dtypes}")
    torch.cuda.memory._set_allocator_settings("expandable_segments:False")
    try:
        buf = torch.empty(sum(t.numel() for _, t in named), dtype=dtypes.pop(), device=named[0][1].device)
    finally:
        torch.cuda.memory._set_allocator_settings("expandable_segments:True")
    assert not _expandable_segments([buf])[0]
    return buf


def _expandable_segments(tensors: List[torch.Tensor]) -> List[bool]:
    segs = [(s["address"], s["address"] + s["total_size"], bool(s.get("is_expandable")))
            for s in torch.cuda.memory_snapshot()]
    out = []
    for t in tensors:
        p = t.data_ptr()
        hit = [e for lo, hi, e in segs if lo <= p < hi]
        if not hit:
            raise RuntimeError("tensor is not in a caching-allocator segment")
        out.append(hit[0])
    return out


def _check_sharding(accelerator) -> None:
    plugin = getattr(accelerator.state, "deepspeed_plugin", None)
    if plugin is not None and plugin.zero_stage == 3:
        raise NotImplementedError("the sglang rollout reads full parameters on each rank: ZeRO-3 shards them")
    if str(getattr(accelerator, "distributed_type", "")).endswith("FSDP"):
        raise NotImplementedError("the sglang rollout reads full parameters on each rank: FSDP shards them")
