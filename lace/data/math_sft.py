from typing import Dict, Optional, Any
import random
from datasets import Dataset
from transformers import PreTrainedTokenizer
from lace.data.loading import smart_load
from lace.utils.logger import init_log, set_log

logger = init_log(__name__, level=20)
set_log(logger, level=20)


def create_math_sft(
    data_path: str,
    split: str,
    num_blocks: int,
    config_name: Optional[str] = None,
    tokenize: bool = True,
    tokenizer: Optional[Any] = None,
    system_prompt: str = "",
    users_template: str = "",
    max_length: int = 1024,
    return_assistant_masks: bool = False,
    swap_prob: float = 0.0,
    special_tag: Optional[str] = None,
) -> Dataset:

    processing_class = tokenizer if tokenize and tokenizer else None

    raw_dataset = smart_load(data_path, config_name=config_name, split=split)

    logger.info(
        f"Load from: {data_path}\n"
        f"Config Name: {config_name}\n"
        f"Data Len : {len(raw_dataset)}\n"
        f"Split    : {split}\n"
        f"Tokenize : {tokenize}\n"
        f"Data Type: dataset.Dataset"
    )

    QUESTION_COL = "question"
    SOLUTIONS_COL = "solutions"
    LABELS_COL = "labels"
    SHORT_COT_COL = "reasoning_steps"
    COMMENT_COL = "comments"

    LABEL_MAP = {
        "<|best|>": "[[best]]",
        "<|success|>": "[[success]]",
        "<|fail|>": "[[fail]]",
    }

    n_raw = len(raw_dataset)
    raw_dataset = raw_dataset.filter(lambda ex: len(ex[SOLUTIONS_COL]) >= num_blocks)
    if len(raw_dataset) != n_raw:
        logger.warning(
            f"Dropped {n_raw - len(raw_dataset)}/{n_raw} questions "
            f"({1 - len(raw_dataset) / n_raw:.2%}) with < {num_blocks} solutions"
        )


    def format_data(examples: dict[str, list]) -> dict[str, list]:
        batch_texts = []


        for idx, (question, solutions, labels, cot_steps_list, comments) in enumerate(zip(
            examples[QUESTION_COL],
            examples[SOLUTIONS_COL],
            examples[LABELS_COL],
            examples[SHORT_COT_COL],
            examples[COMMENT_COL]
        )):

            solutions = solutions[:num_blocks]
            labels = labels[:num_blocks]
            cot_steps_list = cot_steps_list[:num_blocks]
            comments = comments[:num_blocks]

            if swap_prob > 0.0 and len(cot_steps_list) > 1:
                min_len = min([len(steps) for steps in cot_steps_list])
                if min_len > 0:
                    for i in range(len(cot_steps_list)):
                        if random.random() < swap_prob:
                            options = [x for x in range(len(cot_steps_list)) if x != i]
                            if not options: continue
                            j = random.choice(options)

                            k = random.randint(0, min_len - 1)

                            temp = cot_steps_list[i][k]
                            cot_steps_list[i][k] = cot_steps_list[j][k]
                            cot_steps_list[j][k] = temp

            reason_paths_with_label = []
            for i in range(len(solutions)):
                reason_steps = cot_steps_list[i]
                reason_steps = [s.replace("<|im_end|>", "").replace("<|im_start|>", "") for s in reason_steps]
                if processing_class is not None:
                    for _tok in getattr(processing_class, "all_special_tokens", []) or []:
                        if _tok:
                            reason_steps = [s.replace(_tok, "") for s in reason_steps]
                cot_part = "\n".join(reason_steps).strip()
                if special_tag is not None:
                    cot_part = f"<{special_tag}>\n{cot_part}\n</{special_tag}>"
                else:
                    cot_part = f"<think>\n{cot_part}\n</think>"

                label_part = LABEL_MAP[labels[i]]
                if str(comments[i]).strip():
                    comment_part = f"<summary>\n{comments[i]}\n</summary>"
                    reason_paths_with_label.append(f"{cot_part}\n{solutions[i]}\n{comment_part}\n{label_part}")
                else:
                    reason_paths_with_label.append(f"{cot_part}\n{solutions[i]}\n{label_part}")
            qa_pairs = [
                {
                "prompt":
                        [
                            {"role": "system", "content": system_prompt.format(path_index=pidx, num_items=num_blocks)},
                            {"role": "user", "content": users_template.format(question=question, path_index=pidx)},
                        ],
                "completion": [{"role": "assistant", "content": reason_paths_with_label[pidx]}],
                }
                for pidx, _ in enumerate(solutions)
            ]
            batch_texts.append(qa_pairs)

        return {"texts": batch_texts}

    formatted_dataset = raw_dataset.map(
        format_data,
        batched=True,
        remove_columns=None,
    )


    def _tokenize_with_processing(example, processing_class: PreTrainedTokenizer, assistant_only_loss, max_length) -> Dict[str, Any]:
        output = {}
        prompt_ids = processing_class.apply_chat_template(
            example["prompt"],
            truncation=True,
            return_dict=True,
            max_length=max_length,
            add_generation_prompt=True,
        )["input_ids"]
        prompt_completion_processed = processing_class.apply_chat_template(
            example["prompt"] + example["completion"],
            return_dict=True,
            return_assistant_tokens_mask=assistant_only_loss,
            truncation=True,
            max_length=max_length,
            add_generation_prompt=False,
        )
        prompt_completion_ids = prompt_completion_processed["input_ids"]

        if "assistant_masks" in prompt_completion_processed:
            output["assistant_masks"] = prompt_completion_processed["assistant_masks"]

        if not prompt_completion_ids[: len(prompt_ids)] == prompt_ids:
            logger.warning(
                "Mismatch between tokenized prompt and the start of tokenized prompt+completion. "
                "This may be due to unexpected tokenizer behavior, whitespace issues, or special "
                "token handling. Verify that the tokenizer is processing text consistently."
            )
            logger.warning(f"Tokenized prompt IDs: {prompt_ids[:50]}...{prompt_ids[-50:]}")
            logger.warning(f"Tokenized prompt+completion IDs: {prompt_completion_ids[:50]}...{prompt_completion_ids[-50:]}")

        completion_mask = [0] * len(prompt_ids) + [1] * (len(prompt_completion_ids) - len(prompt_ids))

        output["input_ids"] = prompt_completion_ids
        output["completion_mask"] = completion_mask

        output["prefix_len"] = len(prompt_ids)
        output["completion_len"] = len(prompt_completion_ids) - len(prompt_ids)
        output["total_len"] = len(prompt_completion_ids)

        return output


    def batch_tokenizate(examples: dict[str, list]) -> dict[str, list]:
        all_output = []
        for qa_pairs in examples["texts"]:
            tokenized_qas = [
                _tokenize_with_processing(
                    path,
                    processing_class=processing_class,
                    assistant_only_loss=return_assistant_masks,
                    max_length=max_length,
                )
                for path in qa_pairs
            ]
            all_output.append(tokenized_qas)
        return {"input_ids": all_output}

    if tokenize and processing_class is not None:
        tokenized_dataset = formatted_dataset.map(
            batch_tokenizate,
            batched=True,
            remove_columns=None,
        )

    else:
        logger.warning("Tokenizer not passed, skipping tokenization step. This should ONLY be used for RL/Eval purposes.")
        tokenized_dataset = formatted_dataset

    def _flatten_tokenized(examples, indices):
        out = {"input_ids": [], "completion_mask": [], "group_id": [], "thread_idx": []}
        has_masks = any("assistant_masks" in p for paths in examples["input_ids"] for p in paths)
        if has_masks:
            out["assistant_masks"] = []
        for qi, paths in zip(indices, examples["input_ids"]):
            for tidx, p in enumerate(paths):
                gid, t = int(qi), tidx
                out["input_ids"].append(p["input_ids"])
                out["completion_mask"].append(p["completion_mask"])
                out["group_id"].append(gid)
                out["thread_idx"].append(t)
                if has_masks:
                    out["assistant_masks"].append(p["assistant_masks"])
        return out

    def _flatten_text(examples, indices):
        out = {"prompt": [], "completion": [], "group_id": [], "thread_idx": []}
        for qi, qa_pairs in zip(indices, examples["texts"]):
            for tidx, pair in enumerate(qa_pairs):
                gid, t = int(qi), tidx
                out["prompt"].append(pair["prompt"])
                out["completion"].append(pair["completion"])
                out["group_id"].append(gid)
                out["thread_idx"].append(t)
        return out

    flatten_fn = _flatten_tokenized if (tokenize and processing_class is not None) else _flatten_text
    tokenized_dataset = tokenized_dataset.map(
        flatten_fn,
        batched=True,
        with_indices=True,
        remove_columns=tokenized_dataset.column_names,
    )
    if len(tokenized_dataset) % num_blocks != 0:
        raise ValueError(
            f"flattened dataset has {len(tokenized_dataset)} rows, not divisible by "
            f"num_blocks={num_blocks} — a question emitted a short group"
        )
    logger.info(
        f"Flattened to {len(tokenized_dataset)} rows "
        f"({len(tokenized_dataset) // num_blocks} groups x {num_blocks} threads)"
    )


    return tokenized_dataset
