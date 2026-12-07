import json
import copy
import html
from datetime import datetime
from typing import Any, Dict, List, Optional

import torch
import gymnasium as gym
import tales  # noqa: F401

from lace.eval.base import BaseEvalConfig, BaseEvalPipeline
from trl.chat_template_utils import parse_response, qwen3_schema
from lace.utils.logger import init_log, set_log

logger = init_log(__name__, level=20)
set_log(logger, level=20)


class TaleAgentEvalConfig(BaseEvalConfig):
    env_id: str = "tales/TWXCookingWorld-v0"
    max_tool_iterations: int = 10
    max_completion_tokens: int = 256
    num_eval_games: int = 50
    seed_offset: int = 0
    warm_steps_override: int = -1
    shuffle_threads: bool = False
    shuffle_seed: int = 42


class TaleAgentEvalPipeline(BaseEvalPipeline):
    def __init__(self, config: TaleAgentEvalConfig, **kwargs):
        super().__init__(config, **kwargs)
        if not getattr(self.tokenizer, "response_schema", None):
            self.tokenizer.response_schema = qwen3_schema

        self.chat_template = None
        if hasattr(config, "load") and config.load:
            ct_path = getattr(config.load, "chat_template_path", None)
            if ct_path:
                with open(ct_path) as f:
                    self.chat_template = f.read()

        from lace.train.agent.tale_env import TaleEnv
        self._tool_schema = TaleEnv.take_action

    def _prepare_prompts(self, batch):
        raise NotImplementedError("TaleAgentEvalPipeline uses evaluate_games(), not evaluate_batch()")

    def _inference(self, batch):
        raise NotImplementedError("TaleAgentEvalPipeline uses evaluate_games(), not evaluate_batch()")

    def _prepare_prompts(self, batch: Dict[str, Any]) -> List[str]:
        raise NotImplementedError("Agent eval uses evaluate_games() instead")

    def _post_process_and_score(self, batch, completions, prompts,
        token_counts=None,):
        raise NotImplementedError("Agent eval uses evaluate_games() instead")

    def _build_system_prompt(self, thread_idx: int) -> str:
        return (
            "You are playing a text-based game. Your goal is to achieve the highest score.\n\n"
            "Before each action, write EXACTLY 3 short sentences:\n"
            "1) What you observe\n"
            "2) What other paths are doing\n"
            "3) Your decision\n\n"
            "Then call take_action with your chosen command. Keep reasoning under 50 words.\n\n"
            f"You are Path {thread_idx}."
        )

    def _generate_batch(self, prompts: List[List[dict]]) -> List[dict]:
        generate_inputs = self.tokenizer.apply_chat_template(
            conversation=prompts,
            tools=[self._tool_schema],
            chat_template=self.chat_template,
            add_generation_prompt=True,
            tokenize=True,
            padding=True,
            padding_side="left",
            return_tensors="pt",
            return_dict=True,
        ).to(self.model.device)

        with torch.inference_mode():
            output_ids = self.model.generate(
                **generate_inputs,
                max_new_tokens=self.config.max_completion_tokens,
                do_sample=self.config.generate.do_sample if self.config.generate else True,
                temperature=self.config.generate.temperature if self.config.generate else 0.8,
                top_p=self.config.generate.top_p if self.config.generate else 0.95,
                tokenizer=self.tokenizer,
            )

        prompt_length = generate_inputs["input_ids"].shape[1]
        completion_ids = output_ids[:, prompt_length:]

        results = []
        for ids in completion_ids:
            ids_list = ids.tolist()
            if self.tokenizer.pad_token_id in ids_list:
                ids_list = [t for t in ids_list if t != self.tokenizer.pad_token_id]
            try:
                parsed = parse_response(self.tokenizer, ids_list)
                results.append(parsed)
            except Exception:
                content = self.tokenizer.decode(ids_list, skip_special_tokens=True)
                results.append({"role": "assistant", "content": content})

        return results

    def evaluate_single_game(
        self,
        game_seed: int,
        warm_actions: Optional[List[List[str]]] = None,
        warm_conversations: Optional[List[List[dict]]] = None,
        env_id_override: Optional[str] = None,
    ) -> Dict[str, Any]:
        num_threads = self.config.num_threads
        env_id = env_id_override or self.config.env_id

        envs = []
        for _ in range(num_threads):
            env = gym.make(env_id, disable_env_checker=True)
            obs, info = env.reset(seed=game_seed)
            envs.append({"env": env, "obs": obs, "info": info, "done": False,
                         "won": False, "lost": False,
                         "score": 0, "max_score": info.get("max_score", 1),
                         "actions": []})

        if warm_actions:
            for t in range(num_threads):
                for action in (warm_actions[t] if t < len(warm_actions) else []):
                    if envs[t]["done"]:
                        break
                    obs, reward, done, info = envs[t]["env"].step(action)
                    envs[t]["obs"] = obs
                    envs[t]["done"] = done
                    envs[t]["score"] = info.get("score", 0)
                    envs[t]["max_score"] = info.get("max_score", 1) or 1
                    envs[t]["info"] = info

        if warm_conversations:
            conversations = [list(conv) for conv in warm_conversations]
        else:
            conversations = []
            for t in range(num_threads):
                msgs = [
                    {"role": "system", "content": self._build_system_prompt(t)},
                    {"role": "user", "content": envs[t]["obs"]},
                ]
                conversations.append(msgs)

        for iteration in range(self.config.max_tool_iterations):
            if all(e["done"] for e in envs):
                break

            assistant_msgs = self._generate_batch(conversations)

            any_tool_call = False
            for t in range(num_threads):
                if envs[t]["done"]:
                    continue

                msg = assistant_msgs[t]
                conversations[t].append(msg)

                tool_calls = msg.get("tool_calls")
                if not tool_calls:
                    envs[t]["done"] = True
                    continue

                any_tool_call = True
                for tc in tool_calls:
                    if tc.get("type") == "function" and tc.get("function", {}).get("name") == "take_action":
                        args = tc["function"].get("arguments", {})
                        if isinstance(args, str):
                            args = json.loads(args)
                        action = args.get("action", "look")
                        envs[t]["actions"].append(action)

                        obs, reward, done, info = envs[t]["env"].step(action)
                        envs[t]["obs"] = obs
                        envs[t]["done"] = done
                        envs[t]["won"] = info.get("won", False)
                        envs[t]["lost"] = info.get("lost", False)
                        envs[t]["score"] = info.get("score", 0)
                        envs[t]["max_score"] = info.get("max_score", 1) or 1

                        tool_result = {
                            "observation": obs,
                            "reward": float(reward),
                            "done": done,
                            "score": envs[t]["score"],
                            "max_score": envs[t]["max_score"],
                        }
                        admissible = info.get("admissible_commands")
                        if admissible is not None:
                            tool_result["admissible_commands"] = admissible

                        conversations[t].append({
                            "role": "tool",
                            "name": "take_action",
                            "content": json.dumps(tool_result),
                        })

            if not any_tool_call:
                break

        walkthrough = envs[0]["info"].get("extra.walkthrough", [])
        thread_results = []
        for t in range(num_threads):
            envs[t]["env"].close()
            ns = envs[t]["score"] / envs[t]["max_score"] if envs[t]["max_score"] > 0 else 0
            thread_results.append({
                "thread_id": t,
                "score": envs[t]["score"],
                "max_score": envs[t]["max_score"],
                "normalized_score": ns,
                "won": envs[t]["won"],
                "lost": envs[t]["lost"],
                "actions": envs[t]["actions"],
                "num_steps": len(envs[t]["actions"]),
                "done": envs[t]["done"],
            })

        scores = [r["normalized_score"] for r in thread_results]
        steps = [r["num_steps"] for r in thread_results]
        won = [r["won"] for r in thread_results]

        return {
            "game_seed": game_seed,
            "env_id": env_id,
            "walkthrough": walkthrough,
            "walkthrough_len": len(walkthrough),
            "conversations": [copy.deepcopy(conv) for conv in conversations],
            "threads": thread_results,
            "best_normalized_score": max(scores),
            "mean_normalized_score": sum(scores) / len(scores),
            "any_won": any(won),
            "all_won": all(won),
            "num_won": sum(won),
            "mean_steps": sum(steps) / len(steps),
            "min_steps": min(steps),
        }

    def evaluate_games(self, dataset=None) -> Dict[str, Any]:
        results = []
        total_score = 0.0
        num_threads = self.config.num_threads

        if dataset is not None:
            if "thread_id" in dataset.column_names:
                import re
                for g in range(len(dataset) // num_threads):
                    tids = [dataset[g * num_threads + t]["thread_id"] for t in range(num_threads)]
                    if tids != list(range(num_threads)):
                        raise ValueError(
                            f"Dataset group {g} has wrong thread order: {tids}. "
                            f"Expected {list(range(num_threads))}. Sort dataset by thread_id within each group."
                        )
            else:
                import re
                for g in range(min(3, len(dataset) // num_threads)):
                    for t in range(num_threads):
                        sys_msg = dataset[g * num_threads + t]["prompt"][0]["content"]
                        m = re.search(r'You are Path (\d+)', sys_msg)
                        if m and int(m.group(1)) != t:
                            logger.warning(
                                f"Dataset group {g} row {t} has Path {m.group(1)}, expected Path {t}. "
                                f"Thread ordering may be incorrect — add thread_id column for reliable validation."
                            )
                            break

            if self.config.shuffle_threads:
                import random
                shuffle_rng = random.Random(self.config.shuffle_seed)
                logger.info(f"Thread shuffle enabled (seed={self.config.shuffle_seed})")

            num_games = len(dataset) // num_threads
            for g in range(num_games):
                rows = [dataset[g * num_threads + t] for t in range(num_threads)]

                if self.config.shuffle_threads:
                    perm = list(range(num_threads))
                    shuffle_rng.shuffle(perm)
                    while perm == list(range(num_threads)):
                        shuffle_rng.shuffle(perm)
                    rows = [rows[p] for p in perm]
                    if g < 3:
                        logger.info(f"  Game {g}: thread permutation = {perm}")

                game_seed = rows[0]["game_seed"]
                env_id = rows[0].get("env_id", self.config.env_id)
                warm_actions = [r["warm_actions"] for r in rows]
                warm_conversations = [r["prompt"] for r in rows]

                ws = self.config.warm_steps_override
                if ws > 0:
                    warm_actions = [a[:ws] for a in warm_actions]
                    n_msgs = 2 + ws * 2
                    warm_conversations = [conv[:n_msgs] for conv in warm_conversations]

                logger.info(f"Evaluating game {g+1}/{num_games} (seed={game_seed}, warm-start)")
                game_result = self.evaluate_single_game(
                    game_seed, warm_actions=warm_actions, warm_conversations=warm_conversations,
                    env_id_override=env_id,
                )
                results.append(game_result)
                total_score += game_result["best_normalized_score"]

                if (g + 1) % 10 == 0:
                    logger.info(f"  Running avg score: {total_score / (g + 1):.3f}")
        else:
            for i in range(self.config.num_eval_games):
                seed = self.config.seed_offset + i
                logger.info(f"Evaluating game {i+1}/{self.config.num_eval_games} (seed={seed})")

                game_result = self.evaluate_single_game(seed)
                results.append(game_result)
                total_score += game_result["best_normalized_score"]

                if (i + 1) % 10 == 0:
                    logger.info(f"  Running avg score: {total_score / (i + 1):.3f}")

        n = len(results) or 1
        avg_best_score = sum(r["best_normalized_score"] for r in results) / n
        avg_mean_score = sum(r["mean_normalized_score"] for r in results) / n
        win_rate = sum(r["any_won"] for r in results) / n
        all_win_rate = sum(r["all_won"] for r in results) / n
        avg_steps = sum(r["mean_steps"] for r in results) / n

        logger.info(
            f"=== Eval Results ({len(results)} games) ===\n"
            f"  Best score (max across threads): {avg_best_score:.3f}\n"
            f"  Mean score (avg across threads): {avg_mean_score:.3f}\n"
            f"  Win rate (any thread wins):      {win_rate:.3f}\n"
            f"  Win rate (all threads win):      {all_win_rate:.3f}\n"
            f"  Avg steps per thread:            {avg_steps:.1f}"
        )

        eval_result = {
            "num_games": len(results),
            "avg_best_normalized_score": avg_best_score,
            "avg_mean_normalized_score": avg_mean_score,
            "win_rate_any": win_rate,
            "win_rate_all": all_win_rate,
            "avg_steps": avg_steps,
            "games": results,
        }

        self._log_results(eval_result)

        return eval_result

    def _log_results(self, eval_result: Dict[str, Any]):
        try:
            import wandb
            if wandb.run is None:
                return
        except ImportError:
            return

        wandb.log({
            "eval/avg_best_score": eval_result["avg_best_normalized_score"],
            "eval/avg_mean_score": eval_result["avg_mean_normalized_score"],
            "eval/win_rate_any": eval_result["win_rate_any"],
            "eval/win_rate_all": eval_result["win_rate_all"],
            "eval/avg_steps": eval_result["avg_steps"],
            "eval/num_games": eval_result["num_games"],
        })

        columns = ["game", "env_id", "seed", "best_score", "mean_score",
                    "any_won", "num_won", "threads", "mean_steps", "walkthrough_len"]
        table = wandb.Table(columns=columns)
        for g_idx, game in enumerate(eval_result["games"]):
            table.add_data(
                g_idx + 1, game.get("env_id", ""), game["game_seed"],
                game["best_normalized_score"], game["mean_normalized_score"],
                game["any_won"], game["num_won"], len(game["threads"]),
                game["mean_steps"], game.get("walkthrough_len", 0),
            )
        wandb.log({"eval/game_results": table})

        full_html = self._build_html_string(eval_result)
        wandb.log({"eval/detailed_report": wandb.Html(full_html, inject=False)})
        logger.info("Eval results logged to wandb")

    def _build_html_string(self, eval_result: Dict[str, Any]) -> str:
        games = eval_result["games"]
        num_games = eval_result["num_games"]

        def esc(text):
            return html.escape(str(text))

        def format_tool_calls(tool_calls):
            parts = []
            for tc in tool_calls:
                fn = tc.get("function", {})
                name = fn.get("name", "?")
                args = fn.get("arguments", {})
                if isinstance(args, str):
                    try:
                        args = json.loads(args)
                    except Exception:
                        pass
                parts.append(f'<span class="tc-name">{esc(name)}</span>'
                             f'(<span class="tc-args">{esc(json.dumps(args, ensure_ascii=False))}</span>)')
            return "<br>".join(parts)

        def render_message(msg):
            role = msg.get("role", "unknown")
            css_class = f"msg msg-{role}"
            label = role.upper()

            content_parts = []
            text = msg.get("content")
            if text:
                if role == "tool":
                    try:
                        parsed = json.loads(text)
                        text = json.dumps(parsed, indent=2, ensure_ascii=False)
                    except Exception:
                        pass
                    content_parts.append(f'<pre class="tool-json">{esc(text)}</pre>')
                else:
                    content_parts.append(f'<div class="msg-text">{esc(text)}</div>')

            tcs = msg.get("tool_calls")
            if tcs:
                content_parts.append(f'<div class="tool-call">{format_tool_calls(tcs)}</div>')

            tool_name = msg.get("name")
            if tool_name and role == "tool":
                label = f"TOOL ({esc(tool_name)})"

            inner = "\n".join(content_parts) or '<span class="empty">(empty)</span>'
            return f'<div class="{css_class}"><span class="role-label">{label}</span>{inner}</div>'

        lines = [f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<title>TALE Agent Eval Report</title>
<style>
body {{ font-family: 'Segoe UI', system-ui, sans-serif; margin: 20px; background: #f5f5f5; color: #222; }}
h1 {{ color: #333; }}
.summary {{ background: #fff; border-radius: 8px; padding: 16px 24px; margin-bottom: 20px;
           box-shadow: 0 1px 3px rgba(0,0,0,.1); }}
.summary table {{ border-collapse: collapse; }}
.summary td {{ padding: 4px 16px 4px 0; }}
.summary td:first-child {{ font-weight: 600; }}
.game {{ background: #fff; border-radius: 8px; margin-bottom: 16px;
         box-shadow: 0 1px 3px rgba(0,0,0,.1); overflow: hidden; }}
.game-header {{ padding: 12px 20px; cursor: pointer; display: flex; justify-content: space-between;
               align-items: center; user-select: none; }}
.game-header:hover {{ background: #f0f0f0; }}
.game-header .score {{ font-weight: 700; }}
.game-header .score.win {{ color: #16a34a; }}
.game-header .score.lose {{ color: #dc2626; }}
.game-body {{ display: none; padding: 0 20px 16px; }}
.game.open .game-body {{ display: block; }}
.thread {{ border: 1px solid #e5e7eb; border-radius: 6px; margin: 10px 0; padding: 12px; }}
.thread-header {{ font-weight: 600; margin-bottom: 8px; padding-bottom: 6px; border-bottom: 1px solid #eee; }}
.thread-header .t-score {{ float: right; }}
.msg {{ margin: 6px 0; padding: 8px 12px; border-radius: 6px; font-size: 14px; line-height: 1.5; }}
.msg-system {{ background: #f3e8ff; border-left: 3px solid #a855f7; }}
.msg-user {{ background: #e0f2fe; border-left: 3px solid #0284c7; }}
.msg-assistant {{ background: #f0fdf4; border-left: 3px solid #16a34a; }}
.msg-tool {{ background: #fef9c3; border-left: 3px solid #ca8a04; }}
.role-label {{ display: inline-block; font-weight: 700; font-size: 11px; text-transform: uppercase;
              letter-spacing: .5px; margin-right: 8px; padding: 1px 6px; border-radius: 3px; background: rgba(0,0,0,.06); }}
.msg-text {{ white-space: pre-wrap; word-break: break-word; display: inline; }}
.tool-call {{ margin-top: 4px; padding: 4px 8px; background: rgba(0,0,0,.04); border-radius: 4px;
             font-family: monospace; font-size: 13px; }}
.tc-name {{ color: #7c3aed; font-weight: 600; }}
.tc-args {{ color: #555; }}
.tool-json {{ margin: 0; font-size: 12px; background: rgba(0,0,0,.03); padding: 6px; border-radius: 4px;
             max-height: 200px; overflow-y: auto; }}
.empty {{ color: #999; font-style: italic; }}
.walkthrough {{ font-size: 13px; color: #666; margin: 8px 0; padding: 8px; background: #f9fafb; border-radius: 4px; }}
.arrow {{ transition: transform .2s; display: inline-block; }}
.game.open .arrow {{ transform: rotate(90deg); }}
</style>
<script>
function toggle(id) {{
  document.getElementById(id).classList.toggle('open');
}}
</script>
</head><body>
<h1>TALE Agent Evaluation Report</h1>
<div class="summary"><table>
<tr><td>Generated</td><td>{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</td></tr>
<tr><td>Model</td><td>{esc(self.config.model_path)}</td></tr>
<tr><td>Games</td><td>{num_games}</td></tr>
<tr><td>Threads/Game</td><td>{self.config.num_threads}</td></tr>
<tr><td>Avg Best Score</td><td>{eval_result['avg_best_normalized_score']:.3f}</td></tr>
<tr><td>Avg Mean Score</td><td>{eval_result['avg_mean_normalized_score']:.3f}</td></tr>
<tr><td>Win Rate (any)</td><td>{eval_result['win_rate_any']:.1%}</td></tr>
<tr><td>Win Rate (all)</td><td>{eval_result['win_rate_all']:.1%}</td></tr>
<tr><td>Avg Steps</td><td>{eval_result['avg_steps']:.1f}</td></tr>
</table></div>
"""]

        for g_idx, game in enumerate(games):
            best = game["best_normalized_score"]
            won = game["any_won"]
            score_cls = "win" if won else "lose"
            env_id = game.get("env_id", "")
            seed = game["game_seed"]
            walkthrough = game.get("walkthrough", [])
            conversations = game.get("conversations", [])

            lines.append(
                f'<div class="game" id="game-{g_idx}">'
                f'<div class="game-header" onclick="toggle(\'game-{g_idx}\')">'
                f'<span><span class="arrow">&#9654;</span> Game {g_idx+1} &mdash; {esc(env_id)} (seed={seed})</span>'
                f'<span class="score {score_cls}">Best: {best:.2f} | Won: {"Yes" if won else "No"} '
                f'| Threads won: {game["num_won"]}/{len(game["threads"])}</span>'
                f'</div><div class="game-body">'
            )

            if walkthrough:
                lines.append(f'<div class="walkthrough"><b>Walkthrough ({len(walkthrough)} steps):</b> '
                             f'{esc(" → ".join(walkthrough))}</div>')

            for t_idx, thread in enumerate(game["threads"]):
                ns = thread["normalized_score"]
                t_won = thread["score"] >= thread["max_score"]
                t_cls = "win" if t_won else "lose"
                lines.append(
                    f'<div class="thread">'
                    f'<div class="thread-header">Thread {t_idx} '
                    f'<span class="t-score {t_cls}">'
                    f'Score: {thread["score"]}/{thread["max_score"]} ({ns:.2f}) '
                    f'| Steps: {thread["num_steps"]} | Done: {thread["done"]}</span></div>'
                )
                if t_idx < len(conversations):
                    for msg in conversations[t_idx]:
                        lines.append(render_message(msg))
                else:
                    lines.append('<div class="empty">No conversation recorded</div>')
                lines.append("</div>")

            lines.append("</div></div>")

        lines.append("</body></html>")
        return "\n".join(lines)
