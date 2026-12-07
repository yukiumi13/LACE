from pydantic import BaseModel

import wandb
import os
import pandas as pd
from typing import Literal
from lace.utils.save import to_str
from lace.eval.grading import BatchGrader, OrderedListScore
from lace.eval.scoring import extract_answers, first_claim, parse_gt_list

_DEBUG = True
from lace.utils.logger import init_log, is_master
logger = init_log(__name__, level = 10 + (_DEBUG * 10))

BEST_TAG = "[[best]]"


class CorrectnessRewardConfig(BaseModel):
    weight: float
    reduction: Literal["first_best", "mean"]
    answer_column: str = "ground_truth"


class CorrectnessReward:
    _grader_mode = "dual"

    def __init__(self, config: CorrectnessRewardConfig, tokenizer=None, **kwargs):
        self.cfg = config
        self.answer_column = config.answer_column
        self.weight = config.weight
        self.tokenizer = tokenizer
        self.__name__ = f"correctness/{config.reduction}"
        self._debug_pq_path = None
        self._step_counter = 0
        self._verdicts: dict = {}

    def grade(self, texts: list, references: list) -> None:
        g = BatchGrader(self._grader_mode)
        plans = []
        for t, r in zip(texts, references):
            gt = parse_gt_list(r if r is not None else "")
            answers = extract_answers(t or "", len(gt))
            plans.append((OrderedListScore(g, answers, gt), bool(answers)))
        g.finalize()
        if g.mode != self._grader_mode:
            logger.warning(f"reward grader degraded to {g.mode} for this step")
        self._verdicts = {(t, r): (p.resolve(), answered)
                          for t, r, (p, answered) in zip(texts, references, plans)}

    def direct_verify_reward(self, completion: str, reference_answer: str) -> float:
        key = (completion, reference_answer)
        if key not in self._verdicts:
            self.grade([completion], [reference_answer])
        return self._verdicts[key][0]

    def __call__(self, completions, completion_ids, num_threads, **kwargs):
        reference_answers = kwargs[self.answer_column]
        final_rewards = []

        completion_strings = []
        if completions and isinstance(completions[0], list) and completions[0] and isinstance(completions[0][0], dict):
            completion_strings = [item[0]['content'] for item in completions]
        else:
            completion_strings = completions

        to_grade, refs = list(completion_strings), list(reference_answers)
        if self.cfg.reduction == "first_best":
            if self.tokenizer is None:
                raise RuntimeError("first_best needs the tokenizer (prepare_rewards(..., tokenizer=...))")
            self._first_best_winners = []
            for i in range(0, len(completion_strings), num_threads):
                chunk = completion_strings[i:i + num_threads]
                j, cut = first_claim(chunk, self.tokenizer, BEST_TAG)
                if j is None:
                    self._first_best_winners.append((None, None))
                else:
                    self._first_best_winners.append((j, chunk[j][:cut]))
                    to_grade.append(chunk[j][:cut])
                    refs.append(reference_answers[i + j])
        self.grade(to_grade, refs)

        if should_log_this_step:= (_DEBUG and wandb.run and not wandb.run.disabled and is_master() and (self._step_counter % 3 == 0)):
            self._debug_rows = []

        for i in range(0, len(completion_strings), num_threads):
            completion_strings_chunk = completion_strings[i:i + num_threads]
            reference_answers_chunk = reference_answers[i:i + num_threads]

            if self.cfg.reduction == "first_best":
                winner_idx, truncated = self._first_best_winners[i // num_threads]
                chunk_rewards = [
                    next((tag for tag in ["[[best]]", "[[success]]", "[[fail]]"] if tag in c), "No Tag")
                    for c in completion_strings_chunk
                ]
                if winner_idx is None:
                    reduced_reward = 0.0
                else:
                    reduced_reward = self.direct_verify_reward(
                        truncated, reference_answers_chunk[winner_idx])
                    chunk_rewards[winner_idx] = reduced_reward
            else:
                chunk_rewards = [self.direct_verify_reward(comp, ref)
                                 for comp, ref in zip(completion_strings_chunk, reference_answers_chunk)]
                reduced_reward = sum(chunk_rewards) / len(chunk_rewards) if chunk_rewards else 0.0

            if should_log_this_step:
                prompts_chunk = kwargs["prompts"][i:i+num_threads]
                self._debug_rows.append([self._step_counter, to_str(prompts_chunk), to_str(completion_strings_chunk), to_str(reference_answers_chunk), to_str(chunk_rewards), reduced_reward])

            final_rewards.append(reduced_reward)

        if should_log_this_step:
            if self._debug_pq_path is None:
                self._debug_pq_path = os.path.join(wandb.run.dir, f"debug_correctness_{self.cfg.reduction}.parquet")
            columns = ["global_step", "prompts", "completions", "reference_answers", "individual_rewards", "reduced_reward"]
            df = pd.DataFrame(self._debug_rows, columns=columns)
            if os.path.exists(self._debug_pq_path):
                df = pd.concat([pd.read_parquet(self._debug_pq_path), df], ignore_index=True)
            df.to_parquet(self._debug_pq_path, index=False)
        self._step_counter += 1

        return [reward * self.weight for reward in final_rewards]
