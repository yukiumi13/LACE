from typing import List

from .layout import GroupLayout, ThreadBatch, make_column_signature, validate_grouped_dataset
from .loading import smart_load
from .math_rl import create_math_rl
from .math_sft import create_math_sft

from lace.utils.logger import init_log

logger = init_log(__name__, level=10)


DATASET_REGISTRY = {
    "math_rl": create_math_rl,
    "math_sft": create_math_sft,
}


def list_datasets() -> List[str]:
    return list(DATASET_REGISTRY.keys())


def _truncate(dataset, truncate_to, split):
    if truncate_to is None:
        return dataset
    if len(dataset) < truncate_to:
        logger.warning(
            f"Requested `truncate_to={truncate_to}`, but split '{split}' only has "
            f"{len(dataset)} samples. Using all available samples."
        )
        return dataset
    logger.info(f"Dataset truncated to {truncate_to} samples.")
    return dataset.select(range(truncate_to))


def prepare_dataset(dataset_type: str, split: str, **kwargs):
    truncate_to = kwargs.pop("truncate_to", None)

    if dataset_type in DATASET_REGISTRY:
        dataset = DATASET_REGISTRY[dataset_type](split=split, **kwargs)
    else:
        config_name = kwargs.pop("name", None)
        if config_name is None:
            config_name = kwargs.pop("config_name", None)
        try:
            dataset = smart_load(dataset_type, config_name=config_name, split=split, **kwargs)
        except Exception as e:
            available = ", ".join(DATASET_REGISTRY.keys())
            raise ValueError(
                f"{e}\n"
                f"Dataset '{dataset_type}' is neither loadable from the hub nor a "
                f"registered type. Registered types: {available}"
            ) from e

    return _truncate(dataset, truncate_to, split)


__all__ = [
    "GroupLayout",
    "ThreadBatch",
    "validate_grouped_dataset",
    "make_column_signature",
    "list_datasets",
    "prepare_dataset",
    "DATASET_REGISTRY",
]
