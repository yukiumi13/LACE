from typing import Optional
from datasets import Dataset
from lace.data.loading import smart_load
from lace.utils.logger import init_log, set_log

logger = init_log(__name__, level=20)
set_log(logger, level=20)


def create_math_rl(
    data_path: str,
    split: str,
    num_blocks: int,
    config_name: Optional[str] = None,
    system_prompt: str = "",
    users_template: str = "",
) -> Dataset:


    raw_dataset = smart_load(data_path, config_name=config_name, split=split)

    logger.info(
        f"Load from: {data_path}\n"
        f"Config Name: {config_name}\n"
        f"Data Len : {len(raw_dataset)}\n"
        f"Split    : {split}\n"
        f"Data Type: dataset.Dataset"
    )

    QUESTION_COL = "question"


    def format_data(examples: dict[str, list], indices: list[int]) -> dict[str, list]:
        outputs = {k: [] for k in examples.keys()}
        outputs["prompt"] = []
        outputs["group_id"] = []
        outputs["thread_idx"] = []

        for idx, question in enumerate(examples[QUESTION_COL]):
            for pidx in range(num_blocks):
                qa_pairs = [
                    {"role": "system", "content": system_prompt.format(path_index=pidx, num_items=num_blocks)},
                    {"role": "user", "content": users_template.format(question=question, path_index=pidx)},
                ]

                outputs["prompt"].append(qa_pairs)
                outputs["group_id"].append(f"q{indices[idx]}")
                outputs["thread_idx"].append(pidx)
                for key in examples.keys():
                    outputs[key].append(examples[key][idx])

        return outputs

    formatted_dataset = raw_dataset.map(
        format_data,
        batched=True,
        with_indices=True,
        remove_columns=raw_dataset.column_names,
    )

    return formatted_dataset
