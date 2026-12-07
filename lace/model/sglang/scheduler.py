import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

import torch

from sglang.srt.managers import schedule_policy
from sglang.srt.managers import scheduler as scheduler_module
from sglang.srt.managers.schedule_batch import BaseFinishReason, FINISH_ABORT, Req, ScheduleBatch
from sglang.srt.managers.schedule_policy import AddReqResult, PrefillAdder, SchedulePolicy
from sglang.srt.managers.scheduler import Scheduler, run_scheduler_process
from sglang.srt.mem_cache.common import release_kv_cache
from sglang.srt.models.registry import ModelRegistry
from sglang.srt.server_args import get_global_server_args

from lace.model.sglang import sampling

TAG = "lace"


class FINISH_GROUP_STOP(BaseFinishReason):
    def to_json(self):
        return {"type": "lace_group_stop"}


class FINISH_IN_HISTORY(BaseFinishReason):
    def to_json(self):
        return {"type": "lace_finished_in_history"}


@dataclass
class _Group:
    reqs: List[Req]
    pad_id: int
    best_patterns: Optional[List[List[int]]]
    done: Dict[int, Tuple[BaseFinishReason, int]] = field(default_factory=dict)
    stop: bool = False


@dataclass
class _State:
    scheduler: Optional[Scheduler] = None
    num_threads: int = 0
    admissible: Set[str] = field(default_factory=set)
    groups: Dict[str, _Group] = field(default_factory=dict)


_STATE = _State()

_TRAIN_STOP: Optional[Tuple[int, ...]] = None
_orig_update_weights_from_tensor = None


def _apply_train_stop(scheduler) -> None:
    scheduler.model_config.hf_eos_token_id = set(_TRAIN_STOP)
    tokenizer = scheduler.tokenizer
    if tokenizer is not None and tokenizer.additional_stop_token_ids:
        tokenizer.additional_stop_token_ids = (set(tokenizer.additional_stop_token_ids) & set(_TRAIN_STOP)) or None


def _tag(req: Req) -> dict:
    params = req.sampling_params.custom_params
    if not params or TAG not in params:
        raise RuntimeError(
            f"request {req.rid} carries no lace group tag; the lattice backend only serves "
            "thread groups (LatticeEngine.generate_groups)"
        )
    tag = params[TAG]
    if tag["num_threads"] != _STATE.num_threads:
        raise RuntimeError(
            f"request {req.rid} is tagged for {tag['num_threads']} threads but the model was "
            f"loaded with num_blocks={_STATE.num_threads}"
        )
    return tag


def _check_server_args(args) -> None:
    must_be_set = ["disable_overlap_schedule", "disable_radix_cache"]
    must_be_unset = ["enable_mixed_chunk", "enable_priority_scheduling", "enable_dp_attention",
                     "enable_lora", "enable_hierarchical_cache", "speculative_algorithm",
                     "prefill_max_requests"]
    must_equal = {"schedule_policy": "fcfs", "disaggregation_mode": "null",
                  "tp_size": 1, "pp_size": 1, "dp_size": 1}
    bad = {k: getattr(args, k) for k in must_be_set if not getattr(args, k)}
    bad |= {k: getattr(args, k) for k in must_be_unset if getattr(args, k)}
    bad |= {k: getattr(args, k) for k, v in must_equal.items() if getattr(args, k) != v}
    if args.chunked_prefill_size is not None and args.chunked_prefill_size > 0:
        bad["chunked_prefill_size"] = args.chunked_prefill_size
    if bad:
        raise ValueError(f"server args incompatible with lattice thread groups: {bad}")
    sampling.check_server_args(args)


_orig_scheduler_init = Scheduler.__init__


def _scheduler_init(self, server_args, *args, **kwargs):
    _check_server_args(server_args)
    _orig_scheduler_init(self, server_args, *args, **kwargs)

    from lace.model.sglang.model import ParallelLlamaSDPAForCausalLM, ParallelQwen3SDPAForCausalLM

    model = self.tp_worker.model_runner.model
    if not isinstance(model, (ParallelQwen3SDPAForCausalLM, ParallelLlamaSDPAForCausalLM)):
        raise RuntimeError(f"expected the lattice sglang model, loaded {type(model).__name__}")
    num_threads = self.model_config.hf_config.num_blocks
    max_reqs = get_global_server_args().pp_max_micro_batch_size
    if max_reqs % num_threads:
        raise ValueError(f"max running requests {max_reqs} is not a multiple of {num_threads} threads")

    self.init_new_token_ratio = self.min_new_token_ratio = self.new_token_ratio = 1.0
    self.new_token_ratio_decay = 0.0
    schedule_policy.CLIP_MAX_NEW_TOKENS = 1 << 62

    _STATE.scheduler = self
    _STATE.num_threads = num_threads
    if _TRAIN_STOP is not None:
        _apply_train_stop(self)


_orig_calc_priority = SchedulePolicy.calc_priority


def order_by_group(waiting_queue: List[Req], num_threads: int, running: Set[str]) -> Tuple[List[Req], Set[str]]:
    slots: Dict[str, List[Optional[Req]]] = {}
    for req in waiting_queue:
        tag = _tag(req)
        gid = tag["group"]
        if gid in running:
            raise RuntimeError(f"group id {gid} is already running")
        group_slots = slots.setdefault(gid, [None] * num_threads)
        if group_slots[tag["thread"]] is not None:
            raise RuntimeError(f"group {gid} has two requests for thread {tag['thread']}")
        group_slots[tag["thread"]] = req
    complete = [gid for gid, s in slots.items() if all(r is not None for r in s)]
    incomplete = [gid for gid in slots if gid not in set(complete)]
    ordered = [r for gid in complete + incomplete for r in slots[gid] if r is not None]
    return ordered, set(complete)


def _calc_priority(self, waiting_queue: List[Req], running_batch=None):
    result = _orig_calc_priority(self, waiting_queue, running_batch)
    waiting_queue[:], _STATE.admissible = order_by_group(waiting_queue, _STATE.num_threads, set(_STATE.groups))
    return result


class GroupPrefillAdder(PrefillAdder):
    _lace_last: Optional[Tuple[str, int]] = None

    def add_one_req(self, req: Req, has_chunked_req: bool, truncation_align_size: Optional[int]):
        tag = _tag(req)
        N, thread = _STATE.num_threads, tag["thread"]
        if thread == 0:
            if tag["group"] not in _STATE.admissible:
                return AddReqResult.OTHER
            input_tokens = self.ceil_paged_tokens(req.extend_input_len)
            new_tokens = max(req.sampling_params.max_new_tokens - len(req.output_ids), 0)
            idle = not self.can_run_list and (self.running_batch is None or not self.running_batch.reqs)
            if N * (input_tokens + new_tokens) >= self.rem_total_tokens:
                if idle:
                    raise RuntimeError(
                        f"one group needs {N * (input_tokens + new_tokens)} KV tokens; the pool "
                        f"has {self.rem_total_tokens}"
                    )
                return AddReqResult.NO_TOKEN
            if N * input_tokens >= self.rem_input_tokens:
                if not self.can_run_list:
                    raise RuntimeError(
                        f"one group needs {N * input_tokens} prefill tokens; raise max_prefill_tokens "
                        f"above {self.rem_input_tokens}"
                    )
                return AddReqResult.OTHER
        elif self._lace_last != (tag["group"], thread - 1):
            raise RuntimeError(f"thread {thread} of group {tag['group']} admitted out of order")

        result = super().add_one_req(req, has_chunked_req, truncation_align_size)
        if not self.can_run_list or self.can_run_list[-1] is not req:
            raise RuntimeError(f"thread {thread} of group {tag['group']} was refused after the group check")
        if thread < N - 1 and result != AddReqResult.CONTINUE:
            raise RuntimeError(f"admission stopped inside group {tag['group']} ({result})")
        self._lace_last = (tag["group"], thread)
        return result


def _register_groups(reqs: List[Req]) -> None:
    N = _STATE.num_threads
    if len(reqs) % N:
        raise RuntimeError(f"extend batch of {len(reqs)} requests is not whole groups of {N}")
    for start in range(0, len(reqs), N):
        members = reqs[start:start + N]
        tag = _tag(members[0])
        gid = tag["group"]
        for t, r in enumerate(members):
            rtag = _tag(r)
            if rtag["group"] != gid or rtag["thread"] != t:
                raise RuntimeError(f"extend batch breaks group {gid} at position {start + t}")
            if len(r.prefix_indices):
                raise RuntimeError(f"thread {t} of group {gid} reuses a cached prefix")
            if r.sampling_params.ignore_eos:
                raise RuntimeError("ignore_eos is not supported for thread groups")
        if len({len(r.origin_input_ids) for r in members}) != 1:
            raise RuntimeError(f"group {gid} prompts differ in length: {[len(r.origin_input_ids) for r in members]}")
        if len({r.sampling_params.max_new_tokens for r in members}) != 1:
            raise RuntimeError(f"group {gid} threads have different max_new_tokens")
        if gid in _STATE.groups:
            raise RuntimeError(f"group {gid} registered twice")
        group = _Group(reqs=members, pad_id=tag["pad_id"], best_patterns=tag["best_patterns"])
        for t, r in enumerate(members):
            r.lace_group, r.lace_thread = group, t
            if _tag(r).get("finished"):
                group.done[t] = (FINISH_IN_HISTORY(), 0)
                r.finished_len = 0
        if len(group.done) == N:
            raise RuntimeError(f"group {gid} has no live thread to resume")
        _STATE.groups[gid] = group


def _check_decode_layout(reqs: List[Req]) -> None:
    N = _STATE.num_threads
    if len(reqs) % N:
        raise RuntimeError(f"decode batch of {len(reqs)} requests is not whole groups of {N}")
    for start in range(0, len(reqs), N):
        group = reqs[start].lace_group
        if any(a is not b for a, b in zip(reqs[start:start + N], group.reqs)):
            raise RuntimeError(f"decode batch breaks a group at position {start}")


_orig_prepare_for_extend = ScheduleBatch.prepare_for_extend
_orig_prepare_for_decode = ScheduleBatch.prepare_for_decode


def _prepare_for_extend(self):
    _register_groups(self.reqs)
    return _orig_prepare_for_extend(self)


def _prepare_for_decode(self):
    _check_decode_layout(self.reqs)
    return _orig_prepare_for_decode(self)


def _retract_decode(self, server_args):
    raise RuntimeError(
        "KV pool exhausted during decode; lattice groups cannot be retracted. Every thread's "
        "max_new_tokens is reserved at admission, so this indicates a bookkeeping bug."
    )


_orig_check_finished = Req.check_finished


def _check_finished(self: Req, new_accepted_len: int = 1):
    group: _Group = self.lace_group
    thread = self.lace_thread
    if thread not in group.done:
        _orig_check_finished(self, new_accepted_len)
        if self.finished():
            reason = self.finished_reason
            finished_len = len(self.output_ids) if self.finished_len is None else self.finished_len
            group.done[thread] = (reason, finished_len)
            group.stop |= isinstance(reason, FINISH_ABORT)
            self.finished_reason = None
            self.finished_len = finished_len
    if thread == len(group.reqs) - 1:
        _close_group_if_done(group)


def _close_group_if_done(group: _Group) -> None:
    if not group.stop and group.best_patterns:
        group.stop = any(
            r.output_ids[-len(p):] == p for r in group.reqs for p in group.best_patterns
        )
    if not group.stop and len(group.done) < len(group.reqs):
        return
    last = len(group.reqs) - 1
    for thread, r in enumerate(group.reqs):
        reason, finished_len = group.done.get(thread, (FINISH_GROUP_STOP(), len(r.output_ids)))
        r.finished_reason, r.finished_len = reason, finished_len
        if thread < last:
            release_kv_cache(r, _STATE.scheduler.tree_cache)
            r.time_stats.completion_time = time.perf_counter()
    del _STATE.groups[_tag(group.reqs[0])["group"]]


_orig_process_batch_result_decode = Scheduler.process_batch_result_decode
_orig_process_batch_result_prefill = Scheduler.process_batch_result_prefill


def force_tokens(reqs: List[Req], live: List[bool]) -> Tuple[List[int], List[int]]:
    rows, ids = [], []
    for i, (r, alive) in enumerate(zip(reqs, live)):
        params = r.sampling_params.custom_params
        force = (params or {}).get(TAG, {}).get("force") if alive else None
        if force is None:
            continue
        n = len(r.output_ids)
        k = n - force["after"]
        if 0 <= k < len(force["ids"]):
            rows.append(i)
            ids.append(force["ids"][k])
            continue
        label = force.get("label")
        if label is None or k < len(force["ids"]):
            continue
        start = label_start(r, force)
        if start is None:
            continue
        j = n - start
        if 0 <= j < len(label["ids"]):
            rows.append(i)
            ids.append(label["ids"][j])
        elif j == len(label["ids"]) + label["max_tokens"]:
            rows.append(i)
            ids.append(label["eos"])
    return rows, ids


def label_start(r: Req, force: Dict) -> Optional[int]:
    label = force["label"]
    begin = force["after"] + len(force["ids"])
    state = getattr(r, "lace_label", None)
    if state is None:
        state = {"next": begin, "depth": label["depth"], "start": None,
                 "events": {int(t): e for t, e in label["events"]}}
        r.lace_label = state
    end = min(len(r.output_ids), begin + label["window"])
    while state["start"] is None and state["next"] < end:
        token = int(r.output_ids[state["next"]])
        state["next"] += 1
        for ch in state["events"].get(token, ""):
            if ch == "{":
                state["depth"] += 1
            elif ch == "}":
                state["depth"] -= 1
            elif state["depth"] <= 0:
                state["start"] = state["next"]
                break
    if state["start"] is None and len(r.output_ids) >= begin + label["window"]:
        state["start"] = begin + label["window"]
    return state["start"]


def _overwrite(batch: ScheduleBatch, result, rows: List[int], values, what: str) -> None:
    if batch.output_ids is not result.next_token_ids:
        raise RuntimeError(f"next decode input is not the sampled-token tensor; cannot {what}")
    result.next_token_ids[rows] = values


def _process_batch_result_decode(self, batch: ScheduleBatch, result):
    live = [r.lace_thread not in r.lace_group.done for r in batch.reqs]
    zombies = [i for i, alive in enumerate(live) if not alive]
    if zombies:
        _overwrite(batch, result, zombies, batch.reqs[zombies[0]].lace_group.pad_id, "pad zombies")
    rows, ids = force_tokens(batch.reqs, live)
    if rows:
        _overwrite(batch, result, rows, torch.tensor(ids, dtype=result.next_token_ids.dtype,
                                                     device=result.next_token_ids.device), "force tokens")
    return _orig_process_batch_result_decode(self, batch, result)


def _process_batch_result_prefill(self, batch: ScheduleBatch, result):
    zombies = [i for i, r in enumerate(batch.reqs) if r.lace_thread in r.lace_group.done]
    if zombies:
        _overwrite(batch, result, zombies, batch.reqs[zombies[0]].lace_group.pad_id, "pad resumed zombies")
    return _orig_process_batch_result_prefill(self, batch, result)


def install() -> None:
    if getattr(Scheduler, "_lace_installed", False):
        return
    import lace.model  # noqa: F401
    from lace.model.sglang.model import EntryClass

    for cls in EntryClass:
        ModelRegistry.models[cls.__name__] = cls

    sampling.install()
    Scheduler.__init__ = _scheduler_init
    Scheduler.process_batch_result_decode = _process_batch_result_decode
    Scheduler.process_batch_result_prefill = _process_batch_result_prefill
    SchedulePolicy.calc_priority = _calc_priority
    scheduler_module.PrefillAdder = GroupPrefillAdder
    ScheduleBatch.prepare_for_extend = _prepare_for_extend
    ScheduleBatch.prepare_for_decode = _prepare_for_decode
    ScheduleBatch.retract_decode = _retract_decode
    Req.check_finished = _check_finished
    Scheduler._lace_installed = True


def run_lattice_scheduler_process(*args, stop_token_ids: Optional[Tuple[int, ...]] = None, **kwargs):
    global _TRAIN_STOP
    install()
    _TRAIN_STOP = stop_token_ids
    _install_checked_weight_push()
    return run_scheduler_process(*args, **kwargs)


def _plain_scheduler_init(self, server_args, *args, **kwargs):
    sampling.check_server_args(server_args)
    _orig_scheduler_init(self, server_args, *args, **kwargs)

    from sglang.srt.models.llama import LlamaForCausalLM
    from sglang.srt.models.qwen3 import Qwen3ForCausalLM

    from lace.model.sglang.model import ROPE_TYPES, check_rope_theta

    model = self.tp_worker.model_runner.model
    hosts = {Qwen3ForCausalLM: "qwen3", LlamaForCausalLM: "llama"}
    if type(model) not in hosts:
        raise RuntimeError(f"expected sglang's Qwen3ForCausalLM or LlamaForCausalLM for a plain checkpoint, "
                           f"loaded {type(model).__name__}")
    check_rope_theta(self.model_config.hf_config, ROPE_TYPES[hosts[type(model)]])
    if _TRAIN_STOP is not None:
        _apply_train_stop(self)


def _checked_update_weights_from_tensor(self, named_tensors, load_format=None):
    if load_format is not None:
        return False, f"lace checks the default load path only, got load_format={load_format!r}"
    model = self.model
    params = dict(model.named_parameters())
    current, hits, written = [None], {}, set()

    def recording(name, loader):
        def weight_loader(param, *a, **kw):
            hits[current[0]] = hits.get(current[0], 0) + 1
            written.add(name)
            return loader(param, *a, **kw)
        return weight_loader

    from sglang.srt.model_loader.weight_utils import default_weight_loader

    saved = {name: p.__dict__.get("weight_loader") for name, p in params.items()}
    for name, p in params.items():
        p.weight_loader = recording(name, saved[name] or default_weight_loader)
    load_weights = model.load_weights
    pushed = []

    def tracked_load_weights(weights):
        def tracked():
            for name, w in weights:
                current[0] = name
                pushed.append(name)
                yield name, w
        return load_weights(tracked())

    model.load_weights = tracked_load_weights
    try:
        result = _orig_update_weights_from_tensor(self, named_tensors, load_format)
    except Exception as e:
        return False, f"weight push raised {type(e).__name__}: {e}"
    finally:
        del model.load_weights
        for name, p in params.items():
            if saved[name] is None:
                del p.weight_loader
            else:
                p.weight_loader = saved[name]
    unconsumed = [n for n in pushed if not hits.get(n)]
    unwritten = sorted(set(params) - written)
    if unconsumed or unwritten:
        return False, (f"weight push incomplete: {len(unconsumed)} pushed tensors reached no parameter "
                       f"{unconsumed[:5]}, {len(unwritten)} engine parameters not written {unwritten[:5]}")
    return result


def _install_checked_weight_push() -> None:
    global _orig_update_weights_from_tensor
    from sglang.srt.model_executor.model_runner import ModelRunner

    if _orig_update_weights_from_tensor is None:
        _orig_update_weights_from_tensor = ModelRunner.update_weights_from_tensor
        ModelRunner.update_weights_from_tensor = _checked_update_weights_from_tensor


def _plain_process_batch_result_decode(self, batch: ScheduleBatch, result):
    rows, ids = force_tokens(batch.reqs, [not r.finished() for r in batch.reqs])
    if rows:
        if self.enable_overlap:
            raise RuntimeError("forced tokens need disable_overlap_schedule=True on the plain engine")
        _overwrite(batch, result, rows, torch.tensor(ids, dtype=result.next_token_ids.dtype,
                                                     device=result.next_token_ids.device), "force tokens")
    return _orig_process_batch_result_decode(self, batch, result)


def run_plain_scheduler_process(*args, stop_token_ids: Optional[Tuple[int, ...]] = None, **kwargs):
    global _TRAIN_STOP

    _TRAIN_STOP = stop_token_ids
    sampling.install()
    Scheduler.__init__ = _plain_scheduler_init
    Scheduler.process_batch_result_decode = _plain_process_batch_result_decode
    _install_checked_weight_push()
    return run_scheduler_process(*args, **kwargs)
