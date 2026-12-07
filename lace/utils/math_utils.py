from math_verify import ExprExtractionConfig, LatexExtractionConfig, LatexNormalizationConfig, parse, verify
from math_verify.errors import TimeoutException
from typing import List

from lace.utils.logger import init_log
logger = init_log(__name__, level=20)


norm_config = LatexNormalizationConfig(
    basic_latex=True,
    units=False,
    malformed_operators=False,
    nits=False,
    boxed="none",
    equations=False
)

prediction_config = [
    LatexExtractionConfig(
        normalization_config=norm_config,
        boxed_match_priority=0
    ),
    ExprExtractionConfig()
]


ground_truth_config = [

    LatexExtractionConfig(
        normalization_config=norm_config,
        boxed_match_priority=0
    ),

    ExprExtractionConfig()
]


def parse_prediction(completion: str):
    if completion is None:
        completion = ""

    elif "\\boxed" not in completion:
        completion = "\\boxed{" + completion + "}"
    return parse(completion, extraction_config=prediction_config)

def parse_ground_truth(ground_truth: str):
    if "\\boxed" not in ground_truth:
        ground_truth = "\\boxed{" + ground_truth + "}"
    return parse(ground_truth, extraction_config=ground_truth_config)

def compute_math_verify(candidates, targets):
    try:
        return verify(candidates, targets, timeout_seconds=30)
    except TimeoutException:
        logger.warning(f"Math verification timed out after 30 seconds. Returning False for all candidates.")
        return False


def extract_all_boxed_contents(text: str) -> List[str]:
    if not isinstance(text, str) or not text.strip():
        return []

    results = []
    current_idx = 0

    while True:
        start_idx = text.find('\\boxed{', current_idx)
        if start_idx == -1:
            break

        content_start = start_idx + len('\\boxed{')
        brace_depth = 1
        end_idx = -1

        for i, char in enumerate(text[content_start:]):
            if char == '{':
                brace_depth += 1
            elif char == '}':
                brace_depth -= 1

            if brace_depth == 0:
                end_idx = content_start + i
                break

        if end_idx != -1:
            content = text[content_start:end_idx].strip()
            if content:
                results.append(content)

            current_idx = end_idx + 1
        else:
            break

    return results
