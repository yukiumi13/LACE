import os
from typing import Optional, Union

from datasets import Dataset, DatasetDict, load_dataset, load_from_disk

from lace.utils.logger import init_log, set_log

logger = init_log(__name__, level=20)
set_log(logger, level=20)

DATA_DIR_ENV = "LACE_DATA_DIR"


def _is_save_to_disk_dir(path: str) -> bool:
    return os.path.isdir(path) and (
        os.path.isfile(os.path.join(path, "dataset_dict.json"))
        or os.path.isfile(os.path.join(path, "state.json"))
    )


def _export_candidate(data_path: str, config_name: Optional[str]) -> Optional[str]:
    root = os.environ.get(DATA_DIR_ENV)
    if not root:
        return None
    base = os.path.join(root, os.path.basename(data_path.rstrip("/")))
    if config_name and config_name != "default":
        sub = os.path.join(base, config_name)
        if _is_save_to_disk_dir(sub):
            return sub
        if _is_save_to_disk_dir(base):
            raise FileNotFoundError(
                f"smart_load: {base} is an export of {data_path} but has no config '{config_name}' "
                f"(expected {sub}); export that config instead of using the default one")
        return None
    return base if _is_save_to_disk_dir(base) else None


def smart_load(
    data_path: str,
    config_name: Optional[str] = None,
    split: Optional[str] = None,
    **load_kwargs,
) -> Union[Dataset, DatasetDict]:
    if _is_save_to_disk_dir(data_path):
        src = data_path
    else:
        src = _export_candidate(data_path, config_name)
    if src is None:
        return load_dataset(data_path, name=config_name, split=split, **load_kwargs)

    if load_kwargs:
        logger.warning(
            f"smart_load: ignoring {sorted(load_kwargs)} — {src} is a "
            "save_to_disk export, not a hub build"
        )
    ds = load_from_disk(src, keep_in_memory=True)
    logger.info(f"smart_load: from-disk export {src} (keep_in_memory, lock-free)")
    if isinstance(ds, DatasetDict):
        if split is None:
            return ds
        if split not in ds:
            raise ValueError(
                f"split '{split}' not in export {src} (has {list(ds)}); "
                f"slice syntax like 'train[:100]' is not supported for exports"
            )
        return ds[split]
    return ds
