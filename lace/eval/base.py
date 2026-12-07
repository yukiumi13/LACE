from abc import ABC, abstractmethod
from typing import Any, Dict, List, Literal, Optional
import torch
from omegaconf import DictConfig, OmegaConf
from pydantic import BaseModel, Field, field_validator
from accelerate import Accelerator
from transformers import StoppingCriteria, StoppingCriteriaList

from lace.utils.configs.base_config import AutoExtraBaseModel
from lace.utils.logger import init_log, set_log
from lace.utils.model_loader import load_model_and_tokenizer, load_tokenizer


class BestTagStoppingCriteria(StoppingCriteria):
    def __init__(self, eos_token_id: int, num_threads: int, tokenizer=None, best_tag: str = "[[best]]"):
        super().__init__()
        self.eos_token_id = eos_token_id
        self.num_threads = num_threads
        if tokenizer is not None:
            self.best_patterns = []
            for variant in (best_tag, " " + best_tag):
                ids = tokenizer.encode(variant, add_special_tokens=False)
                if ids not in self.best_patterns:
                    self.best_patterns.append(ids)
        else:
            self.best_patterns = [[15505, 15862, 5053]]
        self.min_seq_len = min(len(p) for p in self.best_patterns) + 1

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor, **kwargs) -> torch.BoolTensor:
        batch_size = input_ids.shape[0]
        N = self.num_threads
        device = input_ids.device

        if input_ids.shape[1] < self.min_seq_len:
            return torch.zeros(batch_size, dtype=torch.bool, device=device)

        per_seq_match = torch.zeros(batch_size, dtype=torch.bool, device=device)
        for pat in self.best_patterns:
            seq_len = len(pat) + 1
            if input_ids.shape[1] < seq_len:
                continue
            tail = input_ids[:, -seq_len:]
            pattern = torch.tensor(
                pat + [self.eos_token_id],
                device=device, dtype=tail.dtype,
            )
            per_seq_match |= (tail == pattern).all(dim=1)

        n_questions = batch_size // N
        per_q_match = per_seq_match.view(n_questions, N).any(dim=1)
        return per_q_match.repeat_interleave(N)


logger = init_log(__name__)
set_log(logger, level=20)


class GenerationConfig(AutoExtraBaseModel):
    max_new_tokens: int
    do_sample: bool = True
    temperature: float = 0.6
    repetition_penalty: float = 1.0
    top_p: float = 0.95
    top_k: int = 20
    min_p: float = 0.0


class ForceLabelConfig(BaseModel, extra="forbid"):
    text: str = Field(min_length=1)
    max_tokens: int = Field(ge=1)


class ForceAnswerConfig(BaseModel, extra="forbid"):
    text: str = Field(min_length=1)
    max_tokens: int = Field(ge=1)
    label: Optional[ForceLabelConfig] = None


class BaseEvalConfig(AutoExtraBaseModel):
    model_path: str
    model: Optional[AutoExtraBaseModel] = None
    load: Optional[AutoExtraBaseModel] = None
    peft_path: Optional[str] = None
    dtype: str = "bfloat16"
    device_map: Optional[str] = None
    num_threads: int = 4
    generate: Optional[GenerationConfig] = None
    stop_on_best: bool = False
    best_tag: str = "[[best]]"
    grader: str = "dual"
    backend: Literal["hf", "sglang"] = "hf"
    sglang_args: Dict[str, Any] = Field(default_factory=lambda: {"attention_backend": "flashinfer"})
    force_answer: Optional[ForceAnswerConfig] = None
    label_probs: bool = False
    pbest_fallback: bool = False
    resume_source: Optional[str] = None

    @field_validator("sglang_args", mode="before")
    @classmethod
    def _plain_containers(cls, v):
        return OmegaConf.to_container(v, resolve=True) if isinstance(v, DictConfig) else v


def check_lattice_threads(model_cfg_class, model_cfg, num_threads) -> None:
    from lace.model.config import ParallelQwen3SDPAConfig

    if num_threads is None or not issubclass(model_cfg_class, ParallelQwen3SDPAConfig):
        return
    if model_cfg.num_blocks != num_threads:
        raise ValueError(f"num_threads ({num_threads}) != lattice num_blocks ({model_cfg.num_blocks}); "
                         "set evaluation.config.model.num_blocks to num_threads")


class BaseEvalPipeline(ABC):
    supports_sglang = False
    grades_answers = True

    def __init__(self, config: BaseEvalConfig, accelerator: Optional[Accelerator] = None):
        self.config = config
        if self.grades_answers:
            from lace.eval.grading import BatchGrader
            BatchGrader(getattr(config, "grader", "dual"))
        if config.force_answer is not None and config.backend != "sglang":
            raise NotImplementedError("force_answer is implemented in the sglang engines only (backend=sglang)")
        if config.label_probs and config.backend != "sglang":
            raise NotImplementedError("label_probs reads the sglang engines' token logprobs (backend=sglang)")
        if config.pbest_fallback and not config.label_probs:
            raise ValueError("pbest_fallback falls back to the pbest@k winner: set label_probs=true")
        if config.resume_source is not None:
            from lace.eval import force_resume
            force_resume.check_config(config)
        self.accelerator = accelerator if accelerator is not None else Accelerator()

        from lace.model import get_config_class_by_model_type, get_model_class_by_config_class
        from lace.utils.configs.loader import inherit_config_from_base

        model_cfg_class = get_config_class_by_model_type(self.config.model.model_type)
        model_class = get_model_class_by_config_class(model_cfg_class)

        model_cfg = inherit_config_from_base(
            model_cfg_class,
            self.config.model_path,
            **self.config.model.model_dump()
        )
        check_lattice_threads(model_cfg_class, model_cfg, getattr(self.config, "num_threads", None))

        if self.config.backend == "sglang":
            from lace.eval import sglang_backend

            if not self.supports_sglang:
                raise NotImplementedError(f"{type(self).__name__} has no sglang backend")
            sglang_backend.check_config(self.config, model_cfg_class, model_cfg)
            load = config.load.model_dump() if config.load else {}
            self.model = None
            self.tokenizer = load_tokenizer(self.config.model_path, chat_template_path=load.get("chat_template_path"),
                                            eos_token=load.get("eos_token"))
        else:
            load_kwargs = {"dtype": self.config.dtype}
            if hasattr(config, "load") and config.load:
                load_kwargs.update(config.load.model_dump())

            self.model, self.tokenizer = load_model_and_tokenizer(
                model_name_or_path=self.config.model_path,
                peft_path=self.config.peft_path,
                model_class=model_class,
                config=model_cfg,
                **load_kwargs
            )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.tokenizer.padding_side = "left"

        if self.config.backend == "sglang":
            self.engine = sglang_backend.build_engine(self.config, self.tokenizer, self.accelerator.device)
            return
        self.engine = None
        prepared_model = self.accelerator.prepare(self.model)
        self.model = self.accelerator.unwrap_model(prepared_model)

        self.model.eval()

    @abstractmethod
    def _prepare_prompts(self, batch: Dict[str, Any]) -> List[str]:
        pass


    def _generate(
        self, inputs: Dict[str, torch.Tensor]
    ) -> torch.Tensor:
        generate_kwargs = self.config.generate.model_dump()

        if generate_kwargs.get("stop_strings") and "tokenizer" not in generate_kwargs:
            generate_kwargs["tokenizer"] = self.tokenizer

        if generate_kwargs.get("eos_token_id") is None:
            cfg_eos = getattr(self.model.generation_config, "eos_token_id", None)
            cfg_eos = [] if cfg_eos is None else ([cfg_eos] if isinstance(cfg_eos, int) else list(cfg_eos))
            tok_eos = self.tokenizer.eos_token_id
            if tok_eos is not None and tok_eos not in cfg_eos:
                generate_kwargs["eos_token_id"] = cfg_eos + [tok_eos]
                logger.warning(
                    f"tokenizer eos {tok_eos} not in generation_config eos {cfg_eos}; "
                    f"generating with the union {generate_kwargs['eos_token_id']}"
                )

        if self.config.stop_on_best:
            n_threads = getattr(self.config, "num_threads", 1)
            stopping_criteria = StoppingCriteriaList([
                BestTagStoppingCriteria(
                    eos_token_id=self.tokenizer.eos_token_id,
                    num_threads=n_threads,
                    tokenizer=self.tokenizer,
                    best_tag=self.config.best_tag,
                )
            ])
            generate_kwargs["stopping_criteria"] = stopping_criteria

        with torch.inference_mode():
            generated_ids = self.model.generate(
                **inputs,
                **generate_kwargs,
            )
        return generated_ids

    @abstractmethod
    def _inference(self, batch: Dict[str, Any]) -> List[Dict[str, Any]]:
        pass

    @staticmethod
    def _parse_gt_list(gt_raw) -> List[str]:
        from lace.eval.scoring import parse_gt_list
        return parse_gt_list(gt_raw)

    def _post_process_and_score(
        self, batch: Dict[str, Any], inference_results: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        from lace.eval.grading import BatchGrader
        from lace.eval.scoring import QuestionScore, best_or_pbest, label_prob_winner

        grader = BatchGrader(getattr(self.config, "grader", "dual"))

        plans = []
        for i, res in enumerate(inference_results):
            gt_list = self._parse_gt_list(batch['ground_truth'][i])
            plans.append((gt_list, QuestionScore(
                grader, res.get("individual_answers", []), res.get("final_answer", []), gt_list)))

        grader.finalize()

        for i, (res, (gt_list, plan)) in enumerate(zip(inference_results, plans)):
            res["ground_truth"] = gt_list
            res["question"] = batch['question'][i]
            res["grader_mode"] = grader.mode
            res["generation_backend"] = self.config.backend
            if self.config.force_answer is not None:
                res["force_answer"] = {**self.config.force_answer.model_dump(exclude_none=True),
                                       "after": self.config.generate.max_new_tokens}
            res.update(plan.resolve())
            self._extra_scores(res, plan)
            if self.config.label_probs:
                idx = label_prob_winner(res["label_logprobs"])
                res["pbest_thread_idx"] = idx
                res["pbest_at_n"] = res["individual_scores"][idx] if idx is not None else 0.0
                if self.config.pbest_fallback:
                    res["best_or_pbest_at_n"] = best_or_pbest(
                        res["score"], res["individual_scores"], res["best_thread_idx"], idx)

        return inference_results

    def _extra_scores(self, res: Dict[str, Any], plan) -> None:
        pass

    def evaluate_batch(self, batch: Dict[str, Any]) -> List[Dict[str, Any]]:
        inf_results = self._inference(batch)
        return self._post_process_and_score(batch, inf_results)
