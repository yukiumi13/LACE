from lace.eval.benchmarks.math_eval import MathEvalConfig, MathEvalPipeline
from lace.utils.logger import init_log, set_log

logger = init_log(__name__, level=20)
set_log(logger, level=20)

LiveBenchEvalConfig = MathEvalConfig
LiveBenchEvalPipeline = MathEvalPipeline
