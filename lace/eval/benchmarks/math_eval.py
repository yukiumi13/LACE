import torch
from typing import Any, Dict, List

from lace.eval.base import BaseEvalConfig, BaseEvalPipeline
from lace.eval.scoring import extract_solution_list, first_claim
from lace.utils.logger import init_log, set_log

logger = init_log(__name__, level=20)
set_log(logger, level=20)


class MathEvalConfig(BaseEvalConfig):
    system_prompt: str
    users_template: str


class MathEvalPipeline(BaseEvalPipeline):
    supports_sglang = True

    def __init__(self, config: MathEvalConfig, **kwargs):
        super().__init__(config, **kwargs)

    def _prepare_prompts(self, batch: Dict[str, Any]) -> List[str]:
        prompts = []
        questions = batch['question']
        for q in questions:
            for i in range(self.config.num_threads):
                user_content = self.config.users_template.format(
                    question=q,
                    path_index=i
                )
                system_content = self.config.system_prompt.format(path_index=i, num_items=self.config.num_threads)
                messages = [
                    {"role": "system", "content": system_content},
                    {"role": "user", "content": user_content},
                ]
                prompt_str = self.tokenizer.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True
                )
                prompts.append(prompt_str)
        return prompts

    def _inference(self, batch: Dict[str, Any]) -> List[Dict[str, Any]]:
        prompts = self._prepare_prompts(batch)
        n_questions = len(batch['question'])

        resume = None
        if self.config.backend == "sglang" and self.config.resume_source is not None:
            from lace.eval import force_resume

            label_logprobs = None
            completions, per_seq_tokens, gen_steps, resume = force_resume.generate(
                self.engine, self.tokenizer, prompts, self.config)
        elif self.config.backend == "sglang":
            from lace.eval import sglang_backend

            completions, per_seq_tokens, gen_steps, label_logprobs = sglang_backend.generate(
                self.engine, self.tokenizer, prompts, self.config)
        else:
            label_logprobs = None
            inputs = self.tokenizer(
                prompts, return_tensors="pt", padding=True
            ).to(self.model.device)

            with torch.inference_mode():
                generated_ids = self._generate(inputs)

            input_len = inputs["input_ids"].shape[1]
            gen_steps = generated_ids.shape[1] - input_len

            newly_generated_tokens = generated_ids[:, input_len:]

            pad_id = self.tokenizer.pad_token_id
            if pad_id is None and not getattr(self, "_warned_no_pad", False):
                self._warned_no_pad = True
                logger.warning(
                    "tokenizer has no pad_token_id: per_seq_tokens will be PADDED "
                    "batch lengths (equal within a batch) — usable as a rough cost "
                    "ceiling only. Winner selection is unaffected (it re-tokenizes "
                    "claim prefixes), but token-cost tables from this run are not "
                    "comparable with runs that had a pad token."
                )
            per_seq_tokens = []
            for ids in newly_generated_tokens:
                n = (ids != pad_id).sum().item() if pad_id is not None else len(ids)
                per_seq_tokens.append(n)

            completions = self.tokenizer.batch_decode(
                newly_generated_tokens, skip_special_tokens=True
            )
            gen_steps = [gen_steps] * n_questions

        N = self.config.num_threads
        results = []

        for qi in range(n_questions):
            q_completions = completions[qi * N: (qi + 1) * N]
            q_tokens = per_seq_tokens[qi * N: (qi + 1) * N]

            individual_answers = [extract_solution_list(c) for c in q_completions]

            best_tag = getattr(self.config, "best_tag", "[[best]]")
            best_idx, best_cut = first_claim(q_completions, self.tokenizer, best_tag)
            final_answer = (extract_solution_list(q_completions[best_idx][:best_cut])
                            if best_idx is not None else [])

            row = {
                "final_answer": final_answer,
                "best_thread_idx": best_idx,
                "completions": q_completions,
                "per_seq_tokens": q_tokens,
                "gen_steps": gen_steps[qi],
                "individual_answers": individual_answers,
                "prompts": prompts[qi * N: (qi + 1) * N],
            }
            if label_logprobs is not None:
                row["label_logprobs"] = label_logprobs[qi * N: (qi + 1) * N]
            if resume is not None:
                row["resume"] = resume[qi]
            results.append(row)

        return results
