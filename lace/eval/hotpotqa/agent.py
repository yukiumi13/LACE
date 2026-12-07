from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Literal, Optional, Tuple

import torch
from transformers import LogitsProcessor, LogitsProcessorList, set_seed

from lace.eval.base import BaseEvalConfig, BaseEvalPipeline, ForceAnswerConfig
from lace.eval.hotpotqa.grading import f1_score
from lace.eval.hotpotqa.protocol import (LIMIT_REACHED, NO_RESULTS, SEARCH_TOOL, answer_winner, thread_claim,
                                         thread_messages)
from lace.eval.hotpotqa.retrieval import BM25Retriever, render_passages
from lace.eval.scoring import extract_solution_list
from lace.utils.logger import init_log, set_log

logger = init_log(__name__, level=20)
set_log(logger, level=20)

_TOOL_CALL = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)
_BODY = "\x00BODY\x00"
_BODY2 = "\x00BODY2\x00"


def parse_search_calls(text: str) -> List[str]:
    queries = []
    for m in _TOOL_CALL.finditer(text):
        try:
            call = json.loads(m.group(1))
        except json.JSONDecodeError:
            continue
        if not isinstance(call, dict) or call.get("name") != "search":
            continue
        args = call.get("arguments")
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except json.JSONDecodeError:
                continue
        if isinstance(args, dict) and isinstance(args.get("query"), str):
            queries.append(args["query"])
    return queries


def round_calls(text: str, n_searches: int, max_searches: int, calls_per_round: str) -> Tuple[List[str], int]:
    if n_searches >= max_searches:
        return [], 0
    queries = parse_search_calls(text)
    if calls_per_round == "first":
        return queries[:1], 0
    left = max_searches - n_searches
    return queries[:left], max(len(queries) - left, 0)


class _ForcePad(LogitsProcessor):
    def __init__(self, zombie: torch.Tensor, pad_id: int):
        self.zombie = zombie
        self.pad_id = pad_id

    def __call__(self, input_ids, scores):
        if self.zombie.any():
            scores[self.zombie] = float("-inf")
            scores[self.zombie, self.pad_id] = 0.0
        return scores


class HotpotQAAgentEvalConfig(BaseEvalConfig):
    grader: str = "hotpotqa_em"
    system_prompt: str
    users_template: str
    index_dir: str
    max_searches: int = 4
    calls_per_round: Literal["first", "all"] = "first"
    answer_force: ForceAnswerConfig
    seed: int = 0


class _Thread:
    def __init__(self, ids: List[int]):
        self.ids = ids
        self.rounds: List[Dict[str, Any]] = []
        self.n_searches = 0
        self.answer_round: Optional[int] = None
        self.answer_ids: List[int] = []
        self.n_generated = 0

    @property
    def done(self) -> bool:
        return self.answer_round is not None


class HotpotQAAgentEvalPipeline(BaseEvalPipeline):
    supports_sglang = False

    def __init__(self, config: HotpotQAAgentEvalConfig, accelerator=None):
        if config.grader != "hotpotqa_em":
            raise ValueError(f"HotPotQA agent eval grades with hotpotqa_em, got grader={config.grader!r}")
        if config.backend != "hf":
            raise NotImplementedError("HotPotQA agent eval is HF-only: sglang lattice groups need equal "
                                      "prompt lengths")
        if config.stop_on_best:
            raise ValueError("stop_on_best is not part of the HotPotQA agent protocol")
        super().__init__(config, accelerator)
        set_seed(config.seed + self.accelerator.process_index)
        self.retriever = BM25Retriever(config.index_dir)
        tok = self.tokenizer
        self.pad_id = tok.pad_token_id
        cfg_eos = getattr(self.model.generation_config, "eos_token_id", None)
        cfg_eos = [] if cfg_eos is None else ([cfg_eos] if isinstance(cfg_eos, int) else list(cfg_eos))
        self.eos_ids = sorted(set(cfg_eos) | {tok.eos_token_id})
        if self.pad_id not in self.eos_ids:
            raise RuntimeError(f"pad {self.pad_id} is not a stop token {self.eos_ids}: zombie rows would never finish")
        self._init_glue()
        self.force_ids = tok(config.answer_force.text, add_special_tokens=False)["input_ids"]


    def _render(self, messages, tools=None, gen=False) -> str:
        return self.tokenizer.apply_chat_template(messages, tools=tools, add_generation_prompt=gen, tokenize=False)

    def _init_glue(self):
        base = [{"role": "user", "content": "u"}, {"role": "assistant", "content": "A"}]
        head = self._render(base)
        full = self._render(base + [{"role": "tool", "content": _BODY}], gen=True)
        two = self._render(base + [{"role": "tool", "content": _BODY}, {"role": "tool", "content": _BODY2}], gen=True)
        eos_text = self.tokenizer.decode([self.tokenizer.eos_token_id])
        if not full.startswith(head) or "A" + eos_text not in head:
            raise RuntimeError("chat template does not close assistant turns with the eos token")
        self.turn_end_tail = head[head.rindex("A" + eos_text) + 1:]
        self.tool_pre, self.tool_post = full[len(head):].split(_BODY)
        pre2, rest = two[len(head):].split(_BODY)
        self.tool_sep, post2 = rest.split(_BODY2)
        if (pre2, post2) != (self.tool_pre, self.tool_post):
            raise RuntimeError("chat template renders consecutive tool messages with a different wrapper")

    def _encode(self, text: str) -> List[int]:
        return self.tokenizer(text, add_special_tokens=False)["input_ids"]

    def _prepare_prompts(self, batch: Dict[str, Any]) -> List[str]:
        T = self.config.num_threads
        prompts = []
        for q in batch["question"]:
            for i in range(T):
                msgs = thread_messages(self.config.system_prompt, self.config.users_template, q, i, T)
                prompts.append(self._render(msgs, tools=[SEARCH_TOOL], gen=True))
        return prompts


    def _generate_rows(self, rows: List[List[int]], zombie: List[bool], max_new_tokens: int) -> List[List[int]]:
        L = max(len(r) for r in rows)
        input_ids = torch.full((len(rows), L), self.pad_id, dtype=torch.long)
        attn = torch.zeros((len(rows), L), dtype=torch.long)
        for i, r in enumerate(rows):
            input_ids[i, L - len(r):] = torch.tensor(r, dtype=torch.long)
            attn[i, L - len(r):] = 1
        device = self.model.device
        gen_kwargs = self.config.generate.model_dump()
        gen_kwargs["max_new_tokens"] = max_new_tokens
        gen_kwargs["eos_token_id"] = self.eos_ids
        gen_kwargs["pad_token_id"] = self.pad_id
        zmask = torch.tensor(zombie, dtype=torch.bool, device=device)
        gen_kwargs["logits_processor"] = LogitsProcessorList([_ForcePad(zmask, self.pad_id)])
        with torch.inference_mode():
            out = self.model.generate(input_ids=input_ids.to(device), attention_mask=attn.to(device), **gen_kwargs)
        new = out[:, L:].tolist()
        res = []
        for ids in new:
            cut = next((j for j, t in enumerate(ids) if t in self.eos_ids), None)
            res.append(ids[: cut + 1] if cut is not None else ids)
        return res

    def _run_groups(self, groups: List[List[_Thread]], active: List[List[bool]], extra: List[List[List[int]]],
                    max_new_tokens: int) -> List[List[Optional[List[int]]]]:
        rows, zombie, where = [], [], []
        for g, (threads, act, ext) in enumerate(zip(groups, active, extra)):
            for t, (th, a, e) in enumerate(zip(threads, act, ext)):
                rows.append(th.ids + e)
                zombie.append(not a)
                where.append((g, t))
        outs = self._generate_rows(rows, zombie, max_new_tokens)
        res = [[None] * len(threads) for threads in groups]
        for (g, t), ids, z in zip(where, outs, zombie):
            if not z:
                res[g][t] = ids
        return res

    def _inference(self, batch: Dict[str, Any]) -> List[Dict[str, Any]]:
        T = self.config.num_threads
        B = self.config.generate.max_new_tokens
        prompts = self._prepare_prompts(batch)
        groups = [[_Thread(self._encode(prompts[q * T + t])) for t in range(T)] for q in range(len(batch["question"]))]

        for r in range(self.config.max_searches + 1):
            live = [g for g in groups if any(not th.done for th in g)]
            if not live:
                break
            outs = self._run_groups(live, [[not th.done for th in g] for g in live], [[[] for _ in g] for g in live], B)
            pending = {}
            to_force, searches, answers = [], [], []
            for g, threads in enumerate(live):
                for t, th in enumerate(threads):
                    ids = outs[g][t]
                    if ids is None:
                        continue
                    pending[id(th)] = ids
                    ended = bool(ids) and ids[-1] in self.eos_ids
                    raw = self.tokenizer.decode(ids, skip_special_tokens=False)
                    queries, n_limited = round_calls(raw, th.n_searches, self.config.max_searches,
                                                     self.config.calls_per_round)
                    rec = {"text": raw, "n_tokens": len(ids), "truncated": not ended, "forced": False}
                    th.rounds.append(rec)
                    th.n_generated += len(ids)
                    if queries:
                        rec["query"] = queries[0]
                        if self.config.calls_per_round == "all":
                            rec["queries"], rec["n_limited"] = queries, n_limited
                        searches.append((th, ended, queries, n_limited))
                    else:
                        answers.append(th)
                        if not ended:
                            to_force.append((g, t))
            if to_force:
                self._force_answers(live, to_force, pending)
            for th in answers:
                th.answer_round = r
                th.answer_ids = pending[id(th)]
                th.ids = th.ids + pending[id(th)]
            if searches:
                hits = iter(self.retriever.search([q for _, _, queries, _ in searches for q in queries]))
                for th, ended, queries, n_limited in searches:
                    found = [next(hits) for _ in queries]
                    th.rounds[-1]["passages"] = [{"_id": p["_id"], "title": p["title"]} for p in found[0]]
                    if self.config.calls_per_round == "all":
                        th.rounds[-1]["all_passages"] = [[{"_id": p["_id"], "title": p["title"]} for p in ps]
                                                         for ps in found]
                    bodies = [render_passages(ps) if ps else NO_RESULTS for ps in found] + [LIMIT_REACHED] * n_limited
                    own = pending[id(th)][:-1] if ended else pending[id(th)]
                    tool_turn = self.tool_pre + self.tool_sep.join(bodies) + self.tool_post
                    th.ids = th.ids + own + self._encode(self.turn_end_tail + tool_turn)
                    th.n_searches += len(queries)
        for g in groups:
            for th in g:
                if not th.done:
                    raise RuntimeError("thread still searching after max_searches + 1 rounds")
        return [self._question_result(batch, q, groups[q]) for q in range(len(groups))]

    def _force_answers(self, live: List[List[_Thread]], to_force: List[Tuple[int, int]], pending: Dict[int, List[int]]):
        gidx = sorted({g for g, _ in to_force})
        forced = set(to_force)
        groups = [live[g] for g in gidx]
        active = [[(g, t) in forced for t in range(len(live[g]))] for g in gidx]
        extra = [[pending.get(id(th), []) + (self.force_ids if (g, t) in forced else [])
                  for t, th in enumerate(live[g])] for g in gidx]
        outs = self._run_groups(groups, active, extra, self.config.answer_force.max_tokens)
        for gi, g in enumerate(gidx):
            for t, th in enumerate(live[g]):
                ids = outs[gi][t]
                if ids is None:
                    continue
                pending[id(th)] = pending[id(th)] + self.force_ids + ids
                th.n_generated += len(self.force_ids) + len(ids)
                rec = th.rounds[-1]
                rec["forced"] = True
                rec["text"] += self.tokenizer.decode(self.force_ids + ids, skip_special_tokens=False)

    def _question_result(self, batch, q: int, threads: List[_Thread]) -> Dict[str, Any]:
        texts = [self.tokenizer.decode(th.answer_ids, skip_special_tokens=True) for th in threads]
        claims = []
        for th, text in zip(threads, texts):
            claims.append(thread_claim(text, th.answer_round, self.tokenizer, self.config.best_tag))
        win = answer_winner([None if c is None else (c[0], c[1]) for c in claims])
        final = extract_solution_list(texts[win][: claims[win][2]]) if win is not None else []
        return {
            "id": batch["id"][q],
            "type": batch["type"][q],
            "final_answer": final,
            "individual_answers": [extract_solution_list(x) for x in texts],
            "completions": texts,
            "per_seq_tokens": [th.n_generated for th in threads],
            "gen_steps": 0,
            "best_thread_idx": win,
            "claims": [None if c is None else {"round": c[0], "n_tokens": c[1]} for c in claims],
            "threads": [{"rounds": th.rounds, "answer_round": th.answer_round, "n_searches": th.n_searches}
                        for th in threads],
        }

    def _extra_scores(self, res: Dict[str, Any], plan) -> None:
        gt = res["ground_truth"][0]
        f1s = [f1_score(a[-1], gt) if a else 0.0 for a in plan.answers]
        fa = res["final_answer"][-1:]
        res["individual_scores_f1"] = f1s
        res["score_f1"] = f1_score(fa[0], gt) if fa else 0.0
        res["mean_at_n_f1"] = sum(f1s) / len(f1s)
        res["pass_at_n_f1"] = max(f1s)
        res["voting_at_n_f1"] = f1s[plan.vote_idx] if plan.vote_idx is not None else 0.0
