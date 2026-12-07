import json
import os
import signal
import subprocess
import sys
import types

_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

def _find_venv_py() -> str:
    candidates = [
        os.path.join(_REPO, ".venv-dartmath", "bin", "python"),
        os.path.expanduser("~/.venv-dartmath/bin/python"),
    ]
    for p in candidates:
        if os.path.exists(p):
            return p
    return candidates[0]

VENV_PY = _find_venv_py()
VENDOR_DIR = os.path.join(_REPO, "third_party")

DEF_ITEM_TIMEOUT = 5.0
_SPAWN_OVERHEAD = 60.0


class _Timeout(BaseException):
    pass


def _alarm(signum, frame):
    raise _Timeout()


def call_with_timeout(fn, seconds, default):
    signal.signal(signal.SIGALRM, _alarm)
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        return fn()
    except _Timeout:
        return default
    except Exception:
        return default
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, signal.SIG_IGN)


def load_evaluator(dart_math_dir=None):
    sys.path.insert(0, dart_math_dir or VENDOR_DIR)
    stub = types.ModuleType("dart_math.data")
    stub.RespSampleBase = object
    sys.modules["dart_math.data"] = stub
    from dart_math.eval import EvaluatorMath, is_querying4set
    return EvaluatorMath(), is_querying4set


def grade_one(ev, is_q4s, item, timeout=DEF_ITEM_TIMEOUT):
    ref = item.get("ref")
    if ref is None:
        return False
    pred = item.get("pred")
    text = item.get("text")
    if text is not None:
        pred = call_with_timeout(lambda: ev.extract_ans(text), timeout, None)
    if pred is None:
        return False
    if "olympiad" in (item.get("benchmark") or "") and ev.olympiad_math_judger:
        return call_with_timeout(
            lambda: bool(ev.olympiad_math_judger.judge(ref, pred)),
            timeout, False)
    question = item.get("question")
    compare_sets = bool(is_q4s(question)) if question else False
    return call_with_timeout(
        lambda: bool(ev.eq(ref, pred, compare_sets)), timeout, False)


def _worker_main():
    req = json.loads(sys.stdin.read())
    ev, is_q4s = load_evaluator()
    timeout = float(req.get("timeout", DEF_ITEM_TIMEOUT))
    results = [grade_one(ev, is_q4s, i, timeout) for i in req["items"]]
    print(json.dumps({"results": results}))


def dart_available() -> bool:
    return os.path.exists(VENV_PY)


def dart_grade_batch(items, item_timeout=DEF_ITEM_TIMEOUT, on_error="false"):
    items = list(items)
    if not items:
        return []
    fail = None if on_error == "none" else [False] * len(items)
    if not dart_available():
        return fail
    payload = json.dumps({"items": items, "timeout": item_timeout})
    try:
        p = subprocess.run(
            [VENV_PY, "-I", os.path.abspath(__file__), "--worker"],
            input=payload.encode(), capture_output=True,
            timeout=_SPAWN_OVERHEAD + item_timeout * len(items))
        if p.returncode != 0:
            return fail
        return [bool(x) for x in json.loads(p.stdout)["results"]]
    except Exception:
        return fail


if __name__ == "__main__":
    if "--worker" in sys.argv:
        _worker_main()
    else:
        sys.exit("library module; the only CLI mode is --worker "
                 "(spawned by dart_grade_batch)")
