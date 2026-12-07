from __future__ import annotations

from typing import Any, Dict, List, Optional

from transformers import set_seed

from lace.eval.base import BaseEvalConfig, BaseEvalPipeline
from lace.eval.hotpotqa.agent import HotpotQAAgentEvalPipeline, _Thread
from lace.eval.scoring import plurality_class
from lace.eval.webshop.protocol import SHOP_TOOLS, ShopEnv, answer_winner, shop_tools, thread_claim, thread_messages
from lace.utils.logger import init_log, set_log

logger = init_log(__name__, level=20)
set_log(logger, level=20)


class WebShopAgentEvalConfig(BaseEvalConfig):
    grader: str = "webshop"
    system_prompt: str
    users_template: str
    store_dir: str
    response_schema: str = "qwen3"
    max_tool_rounds: int = 10
    seed: int = 0


def run_tool_calls(env: ShopEnv, tool_calls: List[dict]) -> List[str]:
    tools = {m.__name__: m for m in shop_tools(env)}
    bodies = []
    for call in tool_calls:
        if call.get("type") != "function":
            bodies.append(str({"error": f"Unsupported tool call type: {call.get('type')}"}))
            continue
        fn = call["function"]
        try:
            if fn["name"] not in tools:
                raise ValueError(f"Tool {fn['name']} not found.")
            result = tools[fn["name"]](**fn["arguments"])
        except Exception as e:
            result = {"error": str(e)}
        bodies.append(result if isinstance(result, list) else str(result))
    return bodies


def thread_scores(scores: List[float], purchases: List[Optional[dict]], winner: Optional[int]) -> Dict[str, Any]:
    keys = [None if p is None else (p["asin"], tuple(sorted(p["options"].items()))) for p in purchases]
    classes: List[List[int]] = []
    for j, key in enumerate(keys):
        if key is None:
            continue
        for cls in classes:
            if keys[cls[0]] == key:
                cls.append(j)
                break
        else:
            classes.append([j])
    win = plurality_class(classes)
    vote_idx = None if win is None else win[0]
    out = {}
    for suffix, vals in (("", scores), ("_sr", [float(s == 1.0) for s in scores])):
        out["individual_scores" + suffix] = vals
        out["score" + suffix] = vals[winner] if winner is not None else 0.0
        out["mean_at_n" + suffix] = sum(vals) / len(vals)
        out["pass_at_n" + suffix] = max(vals)
        out["voting_at_n" + suffix] = vals[vote_idx] if vote_idx is not None else 0.0
    out["vote_thread_idx"] = vote_idx
    return out


class WebShopAgentEvalPipeline(HotpotQAAgentEvalPipeline):
    supports_sglang = False
    grades_answers = False

    def __init__(self, config: WebShopAgentEvalConfig, accelerator=None):
        if config.grader != "webshop":
            raise ValueError(f"WebShop agent eval scores purchases (grader webshop), got grader={config.grader!r}")
        if config.backend != "hf":
            raise NotImplementedError("WebShop agent eval is HF-only (sglang lattice groups need equal prompt lengths)")
        if config.stop_on_best or config.force_answer is not None:
            raise ValueError("stop_on_best / force_answer are not part of the WebShop agent protocol")
        BaseEvalPipeline.__init__(self, config, accelerator)
        set_seed(config.seed + self.accelerator.process_index)
        from lace.train.trainer_utils import resolve_response_schema
        resolve_response_schema(self.tokenizer, config.response_schema)
        tok = self.tokenizer
        self.pad_id = tok.pad_token_id
        cfg_eos = getattr(self.model.generation_config, "eos_token_id", None)
        cfg_eos = [] if cfg_eos is None else ([cfg_eos] if isinstance(cfg_eos, int) else list(cfg_eos))
        self.eos_ids = sorted(set(cfg_eos) | {tok.eos_token_id})
        if self.pad_id not in self.eos_ids:
            raise RuntimeError(f"pad {self.pad_id} is not a stop token {self.eos_ids}: zombie rows would never finish")
        self._init_glue()

    def _prepare_prompts(self, batch: Dict[str, Any]) -> List[str]:
        T = self.config.num_threads
        return [self._render(thread_messages(self.config.system_prompt, self.config.users_template, q, i, T),
                             tools=SHOP_TOOLS, gen=True)
                for q in batch["question"] for i in range(T)]

    def _parse(self, ids: List[int]) -> dict:
        from trl.chat_template_utils import parse_response
        return parse_response(self.tokenizer, ids)

    def _inference(self, batch: Dict[str, Any]) -> List[Dict[str, Any]]:
        T = self.config.num_threads
        B = self.config.generate.max_new_tokens
        R = self.config.max_tool_rounds
        prompts = self._prepare_prompts(batch)
        n_q = len(batch["question"])
        groups = [[_Thread(self._encode(prompts[q * T + t])) for t in range(T)] for q in range(n_q)]
        envs = [[ShopEnv(self.config.store_dir) for _ in range(T)] for _ in range(n_q)]
        for q in range(n_q):
            for env in envs[q]:
                env.reset(gid=int(batch["gid"][q]))
        env_of = {id(th): env for g, es in zip(groups, envs) for th, env in zip(g, es)}

        for r in range(R + 1):
            live = [g for g in groups if any(not th.done for th in g)]
            if not live:
                break
            outs = self._run_groups(live, [[not th.done for th in g] for g in live], [[[] for _ in g] for g in live], B)
            for g, threads in enumerate(live):
                for t, th in enumerate(threads):
                    ids = outs[g][t]
                    if ids is None:
                        continue
                    ended = bool(ids) and ids[-1] in self.eos_ids
                    msg = self._parse(ids)
                    calls = msg.get("tool_calls") or []
                    rec = {"text": self.tokenizer.decode(ids, skip_special_tokens=False), "n_tokens": len(ids),
                           "truncated": not ended}
                    th.rounds.append(rec)
                    th.n_generated += len(ids)
                    if calls and r < R:
                        env = env_of[id(th)]
                        bodies = run_tool_calls(env, calls)
                        rec["calls"] = [{"name": c.get("function", {}).get("name"),
                                         "arguments": c.get("function", {}).get("arguments")} for c in calls]
                        rec["results"] = bodies
                        own = ids[:-1] if ended else ids
                        tool_turn = self.tool_pre + self.tool_sep.join(bodies) + self.tool_post
                        th.ids = th.ids + own + self._encode(self.turn_end_tail + tool_turn)
                    else:
                        th.answer_round = r
                        th.answer_ids = ids
                        th.answer_content = msg.get("content") or ""
                        th.ids = th.ids + ids
        for g in groups:
            for th in g:
                if not th.done:
                    raise RuntimeError("thread still acting after max_tool_rounds + 1 rounds")
        return [self._question_result(batch, q, groups[q], envs[q]) for q in range(n_q)]

    def _question_result(self, batch, q: int, threads: List[_Thread], envs: List[ShopEnv]) -> Dict[str, Any]:
        claims = [thread_claim(th.answer_content, th.answer_round, self.tokenizer, self.config.best_tag)
                  for th in threads]
        win = answer_winner([None if c is None else (c[0], c[1]) for c in claims])
        purchases = [env._purchase for env in envs]
        return {
            "id": batch["id"][q],
            "gid": int(batch["gid"][q]),
            "best_thread_idx": win,
            "claims": [None if c is None else {"round": c[0], "n_tokens": c[1]} for c in claims],
            "purchases": purchases,
            "_scores": [env.score for env in envs],
            "completions": [th.answer_content for th in threads],
            "per_seq_tokens": [th.n_generated for th in threads],
            "gen_steps": 0,
            "threads": [{"rounds": th.rounds, "answer_round": th.answer_round, "n_actions": env.n_actions}
                        for th, env in zip(threads, envs)],
        }

    def _post_process_and_score(self, batch: Dict[str, Any], inference_results: List[Dict[str, Any]]):
        for i, res in enumerate(inference_results):
            res["question"] = batch["question"][i]
            res["ground_truth"] = [batch["ground_truth"][i]]
            res["grader_mode"] = "webshop"
            res["generation_backend"] = self.config.backend
            res.update(thread_scores(res.pop("_scores"), res["purchases"], res["best_thread_idx"]))
        return inference_results
