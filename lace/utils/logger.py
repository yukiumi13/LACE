import os
import sys
import logging
import importlib.util
from pathlib import Path
from datetime import datetime

_accelerate_spec = importlib.util.find_spec("accelerate")
_ACCELERATE_AVAILABLE = _accelerate_spec is not None

if _ACCELERATE_AVAILABLE:
    from accelerate.state import AcceleratorState

import torch.distributed as dist

logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)

class _DistributedManager:
    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance

    def __init__(self):
        if self._initialized:
            return
        self._initialized = True

        self.use_accelerate = False
        self.rank = 0
        self.is_main_process = True

        if _ACCELERATE_AVAILABLE and os.environ.get("ACCELERATE_PROCESS_ID"):
            try:
                state = AcceleratorState()
                self.rank = state.process_index
                self.is_main_process = state.is_main_process
                self.use_accelerate = True
                return
            except Exception:
                pass

        try:
            if dist.is_available() and dist.is_initialized():
                self.rank = dist.get_rank()
                self.is_main_process = self.rank == 0
                return
        except Exception:
            pass

        rank_keys = ("RANK", "LOCAL_RANK", "SLURM_PROCID", "JSM_NAMESPACE_RANK")
        for key in rank_keys:
            rank_str = os.environ.get(key)
            if rank_str is not None:
                self.rank = int(rank_str)
                self.is_main_process = self.rank == 0
                return

distributed_manager = _DistributedManager()


def get_rank():
    return distributed_manager.rank


def is_master():
    return distributed_manager.is_main_process


logs = set()


try:
    from rich.logging import RichHandler
    from rich.highlighter import RegexHighlighter
    from rich.theme import Theme
    from rich.console import Console
    HAS_RICH = True
    class DistributedHighlighter(RegexHighlighter):
        base_style = "dist."
        highlights = [
            r"(?P<rank>rank\d+)",
            r"(?P<path>/\w+[\w/.-]+)",
            r"(?P<loss>Loss|loss)",
            r"(?P<tag><[^>]+>)",
            r"(?P<key>[\"'][a-zA-Z0-9_.\-]+[\"'])(?=:)",
            r"(?<=: )(?P<dict_value>[\"'].*?[\"']|[\w\.-]+)",
            r"(?P<kwargs_key>\b[\w_]+)(?==)",
            r"(?<==)(?P<kwargs_value>[\w_.-]+)",
            r"(?P<colon>:)(?= )",
            r"(?<=[a-zA-Z0-9_])(?P<equals>=)(?=[a-zA-Z0-9_.\-])"
        ]

    custom_theme = Theme({
            "dist.rank": "bold magenta",
            "dist.path": "underline blue",
            "dist.loss": "bold red",
            "dist.tag":  "bold yellow",
            "dist.key":  "bold cyan",
            "dist.dict_value": "bold blue",
            "dist.kwargs_key": "bold cyan",
            "dist.kwargs_value": "bold blue",
            "dist.colon": "bold yellow",
            "dist.equals": "bold yellow",

            "logging.level.info":     "green",
            "logging.level.debug":    "blue",
            "logging.level.warning":  "yellow",
            "logging.level.error":    "red",
            "logging.level.critical": "magenta",

            "repr.number": "green",
            "repr.url": "underline blue",
        })
except ImportError:
    HAS_RICH = False


class ColoredFormatter(logging.Formatter):
    COLORS = {
        "WARNING": "\033[33m", "INFO": "\033[32m", "DEBUG": "\033[34m",
        "CRITICAL": "\033[35m", "ERROR": "\033[31m"
    }
    RESET = "\033[0m"

    def format(self, record):
        color = self.COLORS.get(record.levelname, "")
        record.msg = f"{color}{record.msg}{self.RESET}"
        return super().format(record)

def _configure_logger(logger, level, path=None, log_all_ranks=False):
    logger.setLevel(level)
    logger.propagate = False
    logger.handlers.clear()

    format_str = f'[%(levelname)s-%(asctime)s-rank{get_rank()}-%(filename)s#%(lineno)d]: %(message)s'

    if log_all_ranks or is_master():
        if HAS_RICH:
            console = Console(stderr=True, theme=custom_theme)
            console_handler = RichHandler(
                console=console,
                rich_tracebacks=True,
                show_path=True,
                show_time=True,
                omit_repeated_times=False,
                markup=True,
                enable_link_path=True,
                highlighter=DistributedHighlighter(),
                keywords=["Epoch", "Step"]
            )
        else:
            console_handler = logging.StreamHandler(sys.stderr)
            console_handler.setFormatter(ColoredFormatter(format_str))

        console_handler.setLevel(level)
        logger.addHandler(console_handler)
    else:
        logger.addHandler(logging.NullHandler())

    if path is not None:
        if is_master():
            path_p = Path(path) / datetime.now().strftime("%Y%m%d_%H%M")
            path_p.mkdir(parents=True, exist_ok=True)

            file_handler = logging.FileHandler(path_p / f'rank{get_rank()}.log', mode='w')
            file_handler.setLevel(level)
            file_handler.setFormatter(logging.Formatter(format_str))
            logger.addHandler(file_handler)

    return logger

import functools
class _LogCatcher:
    def __init__(self, logger, reraise=True):
        self.logger = logger
        self.reraise = reraise

    def __call__(self, func=None, *, reraise=None):
        if func is None:
            return functools.partial(self.__call__, reraise=reraise)

        if reraise is None:
            reraise = self.reraise

        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            try:
                return func(*args, **kwargs)
            except Exception:
                if HAS_RICH:
                    handler = next((h for h in self.logger.handlers if isinstance(h, RichHandler)), None)
                    if handler and handler.console:
                        self.logger.error(f"❌ Function '{func.__name__}' failed!")
                        handler.console.print_exception(show_locals=True, width=180)
                    else:
                        self.logger.exception("Exception occurred")
                else:
                    self.logger.error(f"❌ Function '{func.__name__}' failed!", exc_info=True)

                if reraise: raise
        return wrapper

def init_log(name, level=logging.INFO):
    if (name, level) in logs:
        return logging.getLogger(name)

    logs.add((name, level))
    logger = logging.getLogger(name)

    _configure_logger(logger, level)
    logger.catch = _LogCatcher(logger)

    return logger


def set_log(logger_to_override, level=logging.DEBUG, path=None, log_all_ranks=False):
    _configure_logger(logger_to_override, level, path, log_all_ranks=log_all_ranks)
