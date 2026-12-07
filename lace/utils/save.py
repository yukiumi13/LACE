import os
import inspect
import json
from pathlib import Path
from typing import List, Optional, Union, Dict
from transformers.trainer_callback import TrainerCallback
import shutil

from lace.utils.logger import init_log, set_log
logger = init_log(__name__, level=20)
set_log(logger, level=20)

def find_repo_root(start_path: Union[str, Path]) -> Path:
    path = Path(start_path).resolve()
    if path.is_file():
        path = path.parent

    while True:
        if (path / '.git').exists():
            return path
        parent = path.parent
        if parent == path:
            raise FileNotFoundError("Git repository root not found.")
        path = parent

def backup_code(output_dir: str, exclude_dirs: Optional[List[str]] = None,
                repo_root: Optional[Union[str, Path]] = None):
    if exclude_dirs is None:
        exclude_dirs = ['.git', '.claude', '__pycache__', 'outputs', 'data', 'venv', '.venv', 'experiments', 'latest-run', '*.pyc']

    if repo_root is not None:
        repo_root = Path(repo_root)
    try:
        frame = inspect.currentframe() if repo_root is None else None

        while frame:
            if frame.f_globals.get('__name__') == '__main__':
                main_file_path = inspect.getfile(frame)
                repo_root = find_repo_root(main_file_path)
                break
            frame = frame.f_back

        if repo_root is None:
             raise RuntimeError("Could not locate the __main__ script in the call stack.")

    except Exception as e:
        repo_root = Path(os.getcwd())
        logger.warning(f" Failed to determine Git repository root ({e}). Falling back to CWD: {repo_root}.")

    logger.info(f"Back up code repo: {repo_root.resolve()}")

    output_path = Path(output_dir)
    backup_dir = output_path / 'code_backup'
    backup_dir.mkdir(parents=True, exist_ok=True)

    for item in repo_root.iterdir():
        if item.name in exclude_dirs:
            continue

        source_path = item
        dest_path = backup_dir / item.name

        try:
            if source_path.is_dir():
                shutil.copytree(
                    source_path,
                    dest_path,
                    ignore=shutil.ignore_patterns(*exclude_dirs),
                    dirs_exist_ok=True
                )
            else:
                shutil.copy2(source_path, dest_path)
        except Exception as copy_e:
            logger.warning(f"Failed to copy {source_path} to {dest_path}: {copy_e}")


def to_str(object: Union[List, Dict]) -> str:
    return json.dumps(object, indent=2, ensure_ascii=False)

class SaveBestModelCallback(TrainerCallback):
    def __init__(self, monitor_metric="rewards/mean", trainer=None):
        self.monitor_metric = monitor_metric
        self.best_metric = -float("inf")
        self.best_model_checkpoint = None
        self.trainer = trainer

    def on_log(self, args, state, control, logs, **kwargs):
        if not state.is_world_process_zero:
            return
        logger.info(logs)
        current_metric = logs.get(self.monitor_metric)

        if current_metric is not None and current_metric > self.best_metric:
            self.best_metric = current_metric

            best_model_path = os.path.join(args.output_dir, "best_checkpoint")

            logger.info(f"\n[Step {state.global_step}] Best {self.monitor_metric}: {current_metric:.4f}, saving checkpoint...")

            if self.trainer:
                self.trainer.save_model(best_model_path)

            metadata = {
                "best_step": state.global_step,
                "best_metric": current_metric,
                "monitor_metric": self.monitor_metric
            }
            with open(os.path.join(best_model_path, "best_metadata.json"), "w") as f:
                json.dump(metadata, f, indent=4)
