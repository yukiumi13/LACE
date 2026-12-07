# Vendored: dart-math evaluator (grading modules only)

Source: https://github.com/hkust-nlp/dart-math @ `219b32467b55f7c610195e148b56df3431e1a963`
(MIT, see LICENSE). All `.py` files are **byte-identical** to upstream — do
not edit them; to update, re-copy from a pinned upstream commit and bump the
hash here.

Why vendored instead of pip-installed:

- `dart_math.data` imports `vllm` — incompatible with this stack
  (transformers 5.3). The eval chain only needs the `RespSampleBase` *name*
  from it, so callers stub `sys.modules["dart_math.data"]` before importing
  `dart_math.eval` (see `lace/eval/dart_verify.py`).
- `sympy.parsing.latex.parse_latex` hard-requires `antlr4-python3-runtime`
  **4.11**, while hydra/omegaconf pin **4.9**. The grader
  therefore runs in an isolated venv: `scripts/setup_dartmath_venv.sh`
  creates `<repo>/.venv-dartmath` (sympy, antlr4 4.11, pebble, tqdm — the
  full closure of `dart_math.eval` with data.py stubbed).

Only `eval.py` + `olympiadbench.py` + `parallel.py` + `utils.py` are on the
import path we use (`EvaluatorMath.extract_ans` / `.eq`); `data.py` is kept
for completeness but never actually imported (stubbed).

Entry point: `lace/eval/dart_verify.py` runs the grader in `.venv-dartmath` as a subprocess;
the `dual` grader (`lace/eval/grading.py`) counts an answer correct if math_verify or this
evaluator accepts it.

Context: this is the answer-grading pipeline of the DART-Math benchmark suite (NeurIPS 2024).
