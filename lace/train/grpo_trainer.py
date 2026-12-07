import trl
from packaging import version

if version.parse(trl.__version__) < version.parse("1.9.0"):
    raise ImportError(
        f"AgentParallelGRPOTrainer requires trl>=1.9.0, got {trl.__version__}."
    )

import asyncio
import contextlib
import functools
import hashlib
from typing import Any
from unittest import mock

import torch
from datasets import Dataset
from torch.utils.data import Sampler

import trl.trainer.grpo_trainer as _trl_grpo_module
from trl.chat_template_utils import parse_response
from trl.data_utils import is_conversational
from trl.extras.profiling import profiling_decorator
from trl.trainer.grpo_trainer import GRPOTrainer

from lace.data.layout import AGENT_GROUP_COLUMNS, ThreadBatch, make_column_signature, validate_grouped_dataset
from lace.train.geometry import resolve_grpo_plan
from lace.train.reward_adapter import adapt_reward_funcs
from lace.train.sampler import ChunkedParallelRepeatSampler
from lace.train.sglang_rollout import SglangGeneration, check_sglang_rollout_config
from lace.train.trainer_utils import (
    concat_single_turn_outputs,
    shuffle_tensor_dict_by_blocks,
    trim_trailing_pads,
)
from lace.utils.logger import init_log, set_log

logger = init_log(__name__)
set_log(logger, log_all_ranks=True)


class AgentParallelGRPOTrainer(GRPOTrainer):
    def __init__(self, *args, **kwargs):
        config = kwargs.get("args") or (args[2] if len(args) > 2 else None)
        if config is None:
            raise ValueError("AgentParallelGRPOTrainer requires an explicit GRPOConfig (args=...)")

        num_threads = config.num_threads
        self._lace_num_generations = config.num_generations

        config.num_generations = config.num_generations * num_threads
        if getattr(config, "num_generations_eval", None):
            self._lace_num_generations_eval = config.num_generations_eval
            config.num_generations_eval = config.num_generations_eval * num_threads
        else:
            self._lace_num_generations_eval = None

        if "reward_funcs" in kwargs:
            kwargs["reward_funcs"] = adapt_reward_funcs(kwargs["reward_funcs"], num_threads, self._lace_num_generations)
        elif len(args) > 1:
            args = (*args[:1], adapt_reward_funcs(args[1], num_threads, self._lace_num_generations), *args[2:])

        rollout_seat = contextlib.nullcontext()
        if config.rollout_backend == "sglang":
            check_sglang_rollout_config(config, environment=kwargs.get("environment_factory") is not None)
            config.use_vllm, config.vllm_mode = True, "colocate"
            rollout_seat = mock.patch.object(
                _trl_grpo_module, "VLLMGeneration",
                functools.partial(SglangGeneration, engine_args=dict(config.sglang_args or {}), seed=config.seed,
                                  num_threads=num_threads),
            )
        with rollout_seat:
            super().__init__(*args, **kwargs)

        self.batch_plan = resolve_grpo_plan(
            num_threads=num_threads,
            num_generations=self._lace_num_generations,
            generation_batch_size=self.args.generation_batch_size,
            model_config=self.model.config,
            per_device_train_batch_size=self.args.per_device_train_batch_size,
        )
        assert self.num_generations == self.batch_plan.trl_num_generations

        chunk_groups = getattr(self.args, "generation_chunk_groups", None)
        if chunk_groups is not None and chunk_groups < 1:
            raise ValueError(f"generation_chunk_groups must be >= 1, got {chunk_groups}")
        self._generation_chunk_rows = (
            chunk_groups * num_threads if chunk_groups is not None else None
        )

        if getattr(self, "multi_objective_aggregation", "sum_then_normalize") == "normalize_then_sum" \
                and num_threads > 1:
            raise NotImplementedError(
                "multi_objective_aggregation='normalize_then_sum' is not supported for "
                "parallel threads; use 'sum_then_normalize'."
            )
        if self.args.decode_aligned_attention and self.use_vllm and self.args.rollout_backend != "sglang":
            raise ValueError("decode_aligned_attention aligns with HF generate(); it is undefined under use_vllm")

        if self.train_dataset is not None:
            signature_fn = None
            cols = getattr(self.train_dataset, "column_names", None) or []
            if all(c in cols for c in AGENT_GROUP_COLUMNS):
                signature_fn = make_column_signature(AGENT_GROUP_COLUMNS)
            validate_grouped_dataset(
                self.train_dataset, num_threads,
                signature_fn=signature_fn, what="train_dataset",
            )


    def _get_train_sampler(self, dataset: Dataset | None = None) -> Sampler:
        if dataset is None:
            dataset = self.train_dataset
        return ChunkedParallelRepeatSampler(
            data_source=dataset,
            num_generations_per_group=self.batch_plan.num_generations,
            num_threads_per_group=self.batch_plan.num_threads,
            num_groups_per_batch=self.batch_plan.num_groups_per_batch,
            replica_pad_count=self.num_iterations * self.args.steps_per_generation,
            shuffle=self.shuffle_dataset,
            seed=self.args.seed,
        )

    def _get_eval_sampler(self, eval_dataset) -> Sampler:
        T = self.batch_plan.num_threads
        num_generations_eval = self._lace_num_generations_eval or 1
        global_eval_batch_size = self.args.per_device_eval_batch_size * self.accelerator.num_processes
        num_groups_per_batch = global_eval_batch_size // (num_generations_eval * T)
        if num_groups_per_batch == 0:
            raise ValueError(
                f"Evaluation batch size ({global_eval_batch_size}) too small for one group: "
                f"needs num_generations_eval ({num_generations_eval}) x num_threads ({T}) rows."
            )
        return ChunkedParallelRepeatSampler(
            data_source=eval_dataset,
            num_generations_per_group=num_generations_eval,
            num_threads_per_group=T,
            num_groups_per_batch=num_groups_per_batch,
            shuffle=False,
            seed=self.args.seed,
        )


    @profiling_decorator
    def _prepare_inputs(self, generation_batch: dict[str, torch.Tensor | Any]) -> dict[str, torch.Tensor | Any]:
        T = self.batch_plan.num_threads
        with mock.patch.object(
            _trl_grpo_module, "shuffle_sequence_dict",
            lambda tensor_dict: shuffle_tensor_dict_by_blocks(tensor_dict, T),
        ):
            return super()._prepare_inputs(generation_batch)


    def _generate_single_turn(self, prompt_ids, images, multimodal_fields):
        unwrapped = self.accelerator.unwrap_model(self.model)
        was_training = unwrapped.training
        unwrapped.eval()
        orig_generate = unwrapped.generate

        def _generate_with_tokenizer(*g_args, **g_kwargs):
            g_kwargs.setdefault("tokenizer", self.processing_class)
            return orig_generate(*g_args, **g_kwargs)

        unwrapped.generate = _generate_with_tokenizer
        try:
            rows = self._generation_chunk_rows
            if self.use_vllm or rows is None or len(prompt_ids) <= rows:
                completion_ids, logprobs = super()._generate_single_turn(
                    prompt_ids, images, multimodal_fields
                )
            else:
                parts = []
                for i in range(0, len(prompt_ids), rows):
                    parts.append(
                        super()._generate_single_turn(
                            prompt_ids[i : i + rows],
                            images[i : i + rows] if images else None,
                            {k: v[i : i + rows] for k, v in multimodal_fields.items()}
                            if multimodal_fields
                            else multimodal_fields,
                        )
                    )
                completion_ids, logprobs = concat_single_turn_outputs(parts)
            if logprobs is None:
                pad_id = self.processing_class.pad_token_id
                if pad_id is not None:
                    trim_trailing_pads(completion_ids, pad_id)
            return completion_ids, logprobs
        finally:
            try:
                del unwrapped.generate
            except AttributeError:
                pass
            if was_training:
                unwrapped.train()


    def _generate_and_score_completions(
        self, inputs: list[dict[str, torch.Tensor | Any]]
    ) -> dict[str, torch.Tensor | Any]:
        plan = self.batch_plan
        plan.layout.check_batch_rows(len(inputs), "generation batch")

        if self.state.global_step == 0 and getattr(self, "_step", 0) == 0:
            T = plan.num_threads
            hashes = [
                hashlib.sha256(str(x["prompt"][1]["content"] if is_conversational(x) else x["prompt"]).encode())
                .hexdigest()[-8:]
                for x in inputs[:64]
            ]
            logger.info(
                f"Rank {self.accelerator.process_index} | ({len(inputs)} prompts | {T} threads):\n"
                + "\n".join("| " + " | ".join(hashes[i : i + T]) + " |" for i in range(0, len(hashes), T))
            )

        out = super()._generate_and_score_completions(inputs)

        if self.scale_rewards == "group":
            correction = plan.group_std_correction()
            if correction != 1.0:
                out["advantages"] = out["advantages"] * correction

        adv = out["advantages"]
        if adv.numel() and adv.shape[0] % plan.num_threads == 0:
            grouped = ThreadBatch(layout=plan.layout, tensors={"advantages": adv}).grouped("advantages")
            if not torch.allclose(grouped, grouped[:, :1].expand_as(grouped)):
                raise RuntimeError(
                    "advantages differ across threads within a group — thread-group "
                    "alignment was broken between reward adaptation and advantage computation."
                )

        return out


    def _get_per_token_logps_and_entropies(self, model, input_ids, attention_mask, logits_to_keep, *args, **kwargs):
        if self.args.decode_aligned_attention:
            attention_mask = attention_mask.clone()
            attention_mask[:, -logits_to_keep:] = 1
        return super()._get_per_token_logps_and_entropies(
            model, input_ids, attention_mask, logits_to_keep, *args, **kwargs
        )


    def _load_optimizer_and_scheduler(self, checkpoint):
        super()._load_optimizer_and_scheduler(checkpoint)
        if checkpoint is None or not self.is_deepspeed_enabled:
            return
        ds_optimizer = self.model_wrapped.optimizer
        if not hasattr(ds_optimizer, "clip_grad"):
            raise RuntimeError(
                f"{type(ds_optimizer).__name__} has no clip_grad; cannot make the resumed "
                f"run clip at max_grad_norm={self.args.max_grad_norm}"
            )
        if ds_optimizer.clip_grad != self.args.max_grad_norm:
            logger.warning(
                f"resume: checkpoint clip_grad {ds_optimizer.clip_grad} overridden by "
                f"max_grad_norm {self.args.max_grad_norm}"
            )
            ds_optimizer.clip_grad = self.args.max_grad_norm
        else:
            logger.info(f"resume: clip_grad {ds_optimizer.clip_grad} == max_grad_norm")

    def _tool_call_loop(self, prompts, prompt_ids, completion_ids, completions, logprobs, images, multimodal_fields):
        num_threads = self.args.num_threads

        tool_calls = [completion[0].get("tool_calls") for completion in completions]
        idxs_with_tool = [idx for idx, tool_call in enumerate(tool_calls) if tool_call]
        groups_with_tool = set(idx // num_threads for idx in idxs_with_tool)
        idxs_with_tool_set = set(idxs_with_tool)
        idxs_with_tool = []
        for g in sorted(groups_with_tool):
            idxs_with_tool.extend(range(g * num_threads, (g + 1) * num_threads))
        tool_calls_list = [tool_calls[idx] for idx in idxs_with_tool]

        tool_mask = [[1] * len(ids) for ids in completion_ids]
        tool_images = [[] for _ in completion_ids]
        tool_call_count = 0
        tool_failure_count = 0
        iteration_num = 0

        while idxs_with_tool and iteration_num < self.max_tool_calling_iterations:
            prompt_completion_tools = [prompts[i] for i in idxs_with_tool]
            completions_len_before = [len(completions[i]) for i in idxs_with_tool]
            tool_images_len_before = [len(tool_images[i]) for i in idxs_with_tool]
            prompts_len_before = [len(prompts[i]) for i in idxs_with_tool]

            for idx in range(len(idxs_with_tool)):
                idx_with_tool = idxs_with_tool[idx]
                tool_call_list = tool_calls_list[idx]
                if tool_call_list is None:
                    continue
                prompt_completion_tool = prompt_completion_tools[idx]
                sync_tool_dict = self._sync_tool_dicts[idx_with_tool]
                async_tool_dict = self._async_tool_dicts[idx_with_tool]
                prompt_completion_tool.append(completions[idx_with_tool][-1])
                async_coros = []
                tool_call_results = []
                for tool_call in tool_call_list:
                    tool_call_count += 1
                    if tool_call["type"] == "function":
                        function = tool_call["function"]
                        name = function["name"]
                        try:
                            if name in sync_tool_dict:
                                tool_call_results.append((name, sync_tool_dict[name](**function["arguments"])))
                            elif name in async_tool_dict:
                                async_coros.append((name, async_tool_dict[name](**function["arguments"])))
                            else:
                                raise ValueError(f"Tool {name} not found.")
                        except Exception as e:
                            tool_failure_count += 1
                            result = {"error": str(e)}
                            tool_call_results.append((name, result))
                    else:
                        tool_failure_count += 1
                        name = tool_call.get("name", "unknown")
                        tool_call_results.append((name, {"error": f"Unsupported tool call type: {tool_call['type']}"}))

                if async_coros:

                    async def _run_async_tools(async_coros):
                        coros = [coro for _, coro in async_coros]
                        results = await asyncio.gather(*coros, return_exceptions=True)
                        return [(name, result) for (name, _), result in zip(async_coros, results, strict=False)]

                    async_results = asyncio.run_coroutine_threadsafe(
                        _run_async_tools(async_coros), self.async_loop
                    ).result()

                    for name, result in async_results:
                        if isinstance(result, Exception):
                            tool_failure_count += 1
                            tool_call_results.append((name, {"error": str(result)}))
                        else:
                            tool_call_results.append((name, result))

                for name, result in tool_call_results:
                    content = result if isinstance(result, list) else str(result)
                    tool_message = {"role": "tool", "name": name, "content": content}
                    if isinstance(content, list):
                        for part in content:
                            if isinstance(part, dict) and part.get("type") == "image":
                                tool_images[idx_with_tool].append(part["image"])
                    prompt_completion_tool.append(tool_message)
                    completions[idx_with_tool].append(tool_message)

            prompt_completion_tool_ids = []
            for idx in range(len(idxs_with_tool)):
                idx_with_tool = idxs_with_tool[idx]
                tool_messages = []
                for message in reversed(completions[idx_with_tool]):
                    if message["role"] == "tool":
                        tool_messages.insert(0, message)
                    else:
                        break
                suffix_ids = self._get_tool_suffix_ids(tool_messages) if idxs_with_tool[idx] in idxs_with_tool_set else []
                prompt_completion_tool_ids.append(
                    prompt_ids[idx_with_tool] + completion_ids[idx_with_tool] + suffix_ids
                )

            if self.use_vllm and self.vllm_mode == "colocate":
                max_model_len = self.vllm_generation.llm.llm_engine.model_config.max_model_len
            else:
                config = self.model.config.text_config if self._is_vlm else self.model.config
                max_model_len = config.max_position_embeddings
            overlong = [
                len(pct) - len(prompt_ids[i]) > self.max_completion_length or len(pct) >= max_model_len
                for i, pct in zip(idxs_with_tool, prompt_completion_tool_ids, strict=True)
            ]
            overlong_groups = {idxs_with_tool[i] // num_threads for i, o in enumerate(overlong) if o}
            overlong = [idxs_with_tool[i] // num_threads in overlong_groups for i in range(len(idxs_with_tool))]
            for idx in range(len(idxs_with_tool)):
                if overlong[idx]:
                    idx_with_tool = idxs_with_tool[idx]
                    del completions[idx_with_tool][completions_len_before[idx] :]
                    del tool_images[idx_with_tool][tool_images_len_before[idx] :]
                    del prompts[idx_with_tool][prompts_len_before[idx] :]
            idxs_with_tool_set -= {idxs_with_tool[i] for i, o in enumerate(overlong) if o}
            idxs_with_tool = [idx for idx, o in zip(idxs_with_tool, overlong, strict=True) if not o]
            prompt_completion_tool_ids = [
                pct for pct, o in zip(prompt_completion_tool_ids, overlong, strict=True) if not o
            ]
            if not idxs_with_tool:
                break

            merged_images = images
            if any(imgs for imgs in tool_images):
                if merged_images is None:
                    merged_images = [imgs if imgs else None for imgs in tool_images]
                else:
                    merged_images = [
                        (existing or []) + new for existing, new in zip(merged_images, tool_images, strict=True)
                    ]
            loop_images = [merged_images[i] for i in idxs_with_tool] if merged_images else None
            if multimodal_fields:
                loop_multimodal_fields = {}
                for k, v in multimodal_fields.items():
                    selected = [v[i] for i in idxs_with_tool]
                    if isinstance(selected[0], list):
                        selected = [
                            s + [0] * (len(pct) - len(s))
                            for s, pct in zip(selected, prompt_completion_tool_ids, strict=True)
                        ]
                    loop_multimodal_fields[k] = selected
            else:
                loop_multimodal_fields = {}

            post_tool_ids, post_tool_logprobs = self._generate_single_turn(
                prompt_completion_tool_ids, loop_images, loop_multimodal_fields
            )

            for idx in range(len(idxs_with_tool)):
                idx_with_tool = idxs_with_tool[idx]
                completion_tool_length = len(prompt_completion_tool_ids[idx]) - len(prompt_ids[idx_with_tool])
                excess_length = completion_tool_length + len(post_tool_ids[idx]) - self.max_completion_length
                if excess_length > 0:
                    new_len = len(post_tool_ids[idx]) - excess_length
                    post_tool_ids[idx] = post_tool_ids[idx][:new_len]
                    if logprobs is not None:
                        post_tool_logprobs[idx] = post_tool_logprobs[idx][:new_len]

            for idx in range(len(idxs_with_tool)):
                idx_with_tool = idxs_with_tool[idx]
                if idx_with_tool not in idxs_with_tool_set:
                    continue
                prompt_completion_tool_length = len(prompt_completion_tool_ids[idx])
                prompt_length = len(prompt_ids[idx_with_tool])
                completion_length = len(completion_ids[idx_with_tool])
                post_tool_length = len(post_tool_ids[idx])
                tool_length = prompt_completion_tool_length - prompt_length - completion_length
                tool_mask[idx_with_tool] += [0] * tool_length + [1] * post_tool_length
                if logprobs is not None:
                    logprobs[idx_with_tool] += [0.0] * tool_length + post_tool_logprobs[idx]

            for idx in range(len(idxs_with_tool)):
                idx_with_tool = idxs_with_tool[idx]
                if idx_with_tool not in idxs_with_tool_set:
                    continue
                prompt_length = len(prompt_ids[idx_with_tool])
                pct = prompt_completion_tool_ids[idx]
                completion_ids[idx_with_tool] = pct[prompt_length:] + post_tool_ids[idx]

            post_tool_completions = [
                parse_response(self._tokenizer, ids, prefix=prompt_completion_tool_ids[idx]) if ids else {}
                for idx, ids in enumerate(post_tool_ids)
            ]

            for idx in range(len(idxs_with_tool)):
                idx_with_tool = idxs_with_tool[idx]
                if idx_with_tool not in idxs_with_tool_set:
                    continue
                if post_tool_completions[idx]:
                    completions[idx_with_tool].append(post_tool_completions[idx])

            tool_calls_new = [completion.get("tool_calls") if completion else None for completion in post_tool_completions]
            groups_with_new_tool = set()
            for idx, tc in zip(idxs_with_tool, tool_calls_new, strict=True):
                if tc and idx in idxs_with_tool_set:
                    groups_with_new_tool.add(idx // num_threads)

            acted = idxs_with_tool_set
            idxs_with_tool_set = set()
            new_idxs_with_tool = []
            new_tool_calls_list = []
            for g in sorted(groups_with_new_tool):
                for t in range(num_threads):
                    global_idx = g * num_threads + t
                    new_idxs_with_tool.append(global_idx)
                    try:
                        flat_pos = idxs_with_tool.index(global_idx)
                        tc = tool_calls_new[flat_pos] if global_idx in acted else None
                    except ValueError:
                        tc = None
                    new_tool_calls_list.append(tc)
                    if tc:
                        idxs_with_tool_set.add(global_idx)

            idxs_with_tool = new_idxs_with_tool
            tool_calls_list = new_tool_calls_list
            iteration_num += 1

        return tool_mask, completions, completion_ids, logprobs, tool_call_count, tool_failure_count, tool_images
