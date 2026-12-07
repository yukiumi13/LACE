import argparse
import concurrent.futures as cf
import hashlib
import json
import os
import re
import threading

from lace.eval.grading import _string_equal
from lace.eval.scoring import QuestionScore, best_or_pbest, parse_gt_list

MODEL = "gemini-3.8-flash"
PROMPT_VERSION = "lb-judge-v3"
TAIL_CHARS = 6000
BEST_TAG = "[[best]]"

EXTRACT_PROMPT = """Extract a model's final answer to a puzzle. The question asks for {n} item(s), in order.

Question:
{question}

Model response (may be truncated at the start):
<<<
{response}
>>>

Report the model's FINAL answer for each of the {n} items, in order, copied as written (without \\boxed{{}} or markdown). Use what the model states as its final answer (usually inside \\boxed{{}}), not intermediate guesses in its reasoning; several items may be written together, e.g. \\boxed{{a, b, c}}. Only an answer the model presents as its conclusion counts (a \\boxed{{}}, a "final answer" line, or a concluding statement of the answers). If the response stops before stating a final answer (cut off mid-reasoning), every item is null, even if the reasoning above mentions candidate values. If the model gives no final answer for an item, use null. Do not solve the puzzle and do not judge correctness.

Return only JSON: {{"answers": [<string or null>, ... exactly {n}]}}"""

MATCH_PROMPT = """Decide, for each numbered pair, whether the candidate answer means the same as the reference answer to this question.

Question (context only, do not solve it):
{question}

Pairs:
{pairs}

A pair matches if the two name the same thing: ignore case, punctuation, LaTeX/markdown escaping, surrounding words and number formatting ("three" = "3", "D\\&B" = "d&b"). Different things do not match even if one contains the other ("manager" vs "project-manager"). Judge each pair on its own.

Return only JSON: {{"correct": [<true/false>, ... exactly {m}]}}"""


def extract_prompt(question, n, response):
    return EXTRACT_PROMPT.format(question=question, n=n, response=response[-TAIL_CHARS:])


def match_prompt(question, pairs):
    lines = "\n".join(f"{i + 1}. reference: {g!r}  candidate: {a!r}" for i, (a, g) in enumerate(pairs))
    return MATCH_PROMPT.format(question=question, pairs=lines, m=len(pairs))


class Malformed(ValueError):
    pass


def _json_list(raw, field, n):
    text = raw.strip()
    m = re.search(r"\{.*\}", text, re.DOTALL)
    try:
        obj = json.loads(m.group(0) if m else text)
    except json.JSONDecodeError as e:
        raise Malformed(f"not JSON: {text[:80]!r}") from e
    if not isinstance(obj, dict):
        raise Malformed(f"not an object: {text[:80]!r}")
    keys = [k for k in obj if k.lower() == field]
    if len(keys) != 1:
        raise Malformed(f"{field!r} not in reply keys {list(obj)}")
    vals = obj[keys[0]]
    if not isinstance(vals, list) or len(vals) != n:
        raise Malformed(f"judge returned {str(vals)[:80]} as {field} for {n} items")
    return vals


def parse_answers(raw, n):
    return [None if a is None or str(a).strip() == "" else str(a) for a in _json_list(raw, "answers", n)]


def parse_correct(raw, n):
    vals = _json_list(raw, "correct", n)
    if not all(isinstance(c, bool) for c in vals):
        raise Malformed(f"non-bool verdicts: {vals}")
    return vals


def judge_response(judge, question, gt, text):
    answers = parse_answers(judge(extract_prompt(question, len(gt), text)), len(gt))
    correct = [a is not None and _string_equal(a, g) for a, g in zip(answers, gt)]
    ask = [p for p, (a, ok) in enumerate(zip(answers, correct)) if a is not None and not ok]
    if ask:
        verdict = parse_correct(judge(match_prompt(question, [(answers[p], gt[p]) for p in ask])), len(ask))
        for p, ok in zip(ask, verdict):
            correct[p] = ok
    return answers, correct


class JudgeGrader:
    def __init__(self):
        self._verdict = {}
        self._pairs = []
        self._res = None

    def rule(self, pred, gt, ok):
        self._verdict.setdefault((pred, gt), ok)

    def add(self, pred, gt):
        self._pairs.append((pred, gt))
        return len(self._pairs) - 1

    def finalize(self):
        self._res = [self._verdict[p] if p in self._verdict else _string_equal(*p) for p in self._pairs]

    def __getitem__(self, h):
        return self._res[h]

    def __len__(self):
        return len(self._pairs)


class Judge:
    def __init__(self, client, model, cache_path, prompt_version=PROMPT_VERSION):
        self.client, self.model, self.prompt_version = client, model, prompt_version
        self.cache_path, self.lock = cache_path, threading.Lock()
        self.cache = {}
        if cache_path and os.path.exists(cache_path):
            for line in open(cache_path):
                rec = json.loads(line)
                self.cache[rec["key"]] = rec["raw"]

    def __call__(self, prompt):
        key = hashlib.sha256(f"{self.model}\0{self.prompt_version}\0{prompt}".encode()).hexdigest()
        raw = self.cache.get(key)
        if raw is None:
            raw = self.client(self.model, prompt)
            with self.lock:
                self.cache[key] = raw
                if self.cache_path:
                    with open(self.cache_path, "a") as f:
                        f.write(json.dumps({"key": key, "raw": raw}) + "\n")
        return raw


def cache_path(run_dir):
    root = os.path.expanduser("~/.cache/lace_judge")
    os.makedirs(root, exist_ok=True)
    return os.path.join(root, hashlib.sha1(os.path.realpath(run_dir).encode()).hexdigest()[:16] + ".jsonl")


def gemini_client(vertex_project=None, vertex_location="global", json_reply=True):
    from google import genai
    from google.genai import types
    if vertex_project:
        client = genai.Client(vertexai=True, project=vertex_project, location=vertex_location)
        backend = f"vertex:{vertex_project}/{vertex_location}"
    else:
        key = ((os.environ.get("GEMINI_API_KEYS") or "").split(",")[0].strip()
               or (os.environ.get("GEMINI_API_KEY") or "").strip())
        if not key:
            raise SystemExit("set GEMINI_API_KEYS (or GEMINI_API_KEY), or pass --vertex-project")
        client = genai.Client(api_key=key)
        backend = "gemini-api"
    mime = "application/json" if json_reply else "text/plain"
    cfg = types.GenerateContentConfig(temperature=0.0, response_mime_type=mime)

    def call(model, prompt, tries=20, system=None):
        c = cfg if system is None else types.GenerateContentConfig(
            temperature=0.0, response_mime_type=mime, system_instruction=system)
        import random
        import time
        for t in range(tries):
            try:
                r = client.models.generate_content(model=model, contents=prompt, config=c)
                if r.text is not None:
                    return r.text
                block = r.prompt_feedback.block_reason if r.prompt_feedback is not None else None
                if block:
                    raise Blocked(str(block))
                raise ValueError(f"empty reply: {r.candidates[0].finish_reason if r.candidates else None}")
            except Blocked:
                raise
            except Exception:
                if t == tries - 1:
                    raise
                time.sleep(min(120, 2 ** t) + 5 * random.random())
    return call, backend


class Blocked(RuntimeError):
    pass


def dual_verdict(x, slot):
    gt = x["_gt"]
    n = len(gt)
    if slot == "best":
        a, s = x.get("final_answer") or [], x["score"]
    else:
        a, s = (x.get("individual_answers") or [[]] * len(x["completions"]))[slot] or [], x["individual_scores"][slot]
    a = [None if v is None or str(v).strip() == "" else str(v) for v in a[-n:]]
    a += [None] * (n - len(a))
    m = round(s * n)
    for ok in ([False] * n, [v is not None for v in a], [v is not None and _string_equal(v, g) for v, g in zip(a, gt)]):
        if sum(ok) == m:
            return a, ok
    raise ValueError(f"dual score {s} on {n} items does not say which items matched: {a}")


class IncompleteRun(RuntimeError):
    pass


def question_metrics(gt, threads, best, grader=None):
    g = grader if grader is not None else JudgeGrader()

    def ruled(a, ok):
        a = [s if s is not None else "" for s in a]
        for p in range(len(gt)):
            g.rule(a[p], gt[p], ok[p])
        return a
    answers = [a if any(a) else [] for a in (ruled(*o) for o in threads)]
    fa = ruled(*best) if best is not None else []
    qs = QuestionScore(g, answers, fa, gt)
    g.finalize()
    return qs.resolve()


def score_run(results, judge, workers=16):
    jobs = []
    for qi, x in enumerate(results):
        gt = parse_gt_list(x["ground_truth"][0] if isinstance(x["ground_truth"], list) and x["ground_truth"]
                           and isinstance(x["ground_truth"][0], list) else x["ground_truth"])
        x["_gt"] = gt
        for t, c in enumerate(x["completions"]):
            jobs.append((qi, t, c or ""))
        w = x.get("best_thread_idx")
        if w is not None:
            c = x["completions"][w]
            cut = c.find(BEST_TAG)
            jobs.append((qi, "best", c[:cut + len(BEST_TAG)] if cut >= 0 else c))
    out = {}
    with cf.ThreadPoolExecutor(workers) as ex:
        futs = {ex.submit(judge_response, judge, results[qi]["question"], results[qi]["_gt"], text): (qi, slot)
                for qi, slot, text in jobs}
        failed, fallback = [], {"blocked": set(), "malformed": set()}
        for f in cf.as_completed(futs):
            try:
                out[futs[f]] = f.result()
            except (Blocked, Malformed) as e:
                out[futs[f]] = dual_verdict(results[futs[f][0]], futs[f][1])
                fallback["blocked" if isinstance(e, Blocked) else "malformed"].add(futs[f])
            except Exception as e:
                failed.append(f"{futs[f]}: {type(e).__name__}: {str(e)[:120]}")
    if failed:
        raise IncompleteRun(f"{len(failed)}/{len(jobs)} responses not judged, e.g. {failed[0]}")
    rows = []
    for qi, x in enumerate(results):
        gt, k = x["_gt"], len(x["completions"])
        m = question_metrics(gt, [out[(qi, t)] for t in range(k)], out.get((qi, "best")))
        if "pbest_thread_idx" in x:
            p = x["pbest_thread_idx"]
            m.update(pbest_thread_idx=p, pbest_at_n=m["individual_scores"][p] if p is not None else 0.0)
            if "best_or_pbest_at_n" in x:
                m["best_or_pbest_at_n"] = best_or_pbest(m["score"], m["individual_scores"], x.get("best_thread_idx"), p)
        rows.append({"question": x["question"], "ground_truth": gt, "best_thread_idx": x.get("best_thread_idx"),
                     "judge_answers": [out[(qi, t)][0] for t in range(k)],
                     "judge_correct": [out[(qi, t)][1] for t in range(k)],
                     "judge_final": list(out[(qi, "best")]) if (qi, "best") in out else None,
                     **{f"judge_{why}": sorted(str(s) for q, s in slots if q == qi) for why, slots in fallback.items()},
                     **m, "grader_mode": f"judge:{judge.model}:{PROMPT_VERSION}"})
    return rows


def summary(rows):
    mean = lambda k: 100 * sum(r[k] for r in rows) / len(rows)
    return {"n": len(rows), "best_at_k": mean("score"), "mean_at_k": mean("mean_at_n"),
            "pass_at_k": mean("pass_at_n"), "vote_at_k": mean("voting_at_n"),
            "claim_coverage": 100 * sum(r["best_thread_idx"] is not None for r in rows) / len(rows),
            **{f"{k[:-5]}_at_k": mean(k) for k in ("pbest_at_n", "best_or_pbest_at_n") if k in rows[0]},
            "blocked": sum(len(r["judge_blocked"]) for r in rows),
            "malformed": sum(len(r["judge_malformed"]) for r in rows)}


def selftest():
    extracted = {
        "A": ["1", "Cat", "red"], "B": ["one", "dog", "blue"], "C [[best]]": ["1", "cat", "red"], "D": None, "E": "bare",
    }
    same = {("one", "1"): True, ("dog", "cat"): False, ("red", "blue"): False}

    def client(model, prompt):
        if prompt.startswith("Extract"):
            body = prompt.split("<<<\n", 1)[1].split("\n>>>", 1)[0]
            if extracted[body] is None:
                raise Blocked("PROHIBITED_CONTENT")
            if extracted[body] == "bare":
                return json.dumps(["tetrahedron"])
            return json.dumps({"answers": extracted[body]})
        pairs = re.findall(r"reference: '([^']*)'  candidate: '([^']*)'", prompt)
        return json.dumps({"correct": [same[(a, g)] for g, a in pairs]})
    judge = Judge(client, "stub", None)
    rows = [{"question": "q", "ground_truth": ["1", "cat", "blue"], "completions": ["A", "B", "C [[best]]", "D", "E"],
             "best_thread_idx": 2, "individual_answers": [[], [], [], ["1", "dog", "blue"], ["2", "dog", "red"]],
             "individual_scores": [0.0, 0.0, 0.0, 2 / 3, 0.0]}]
    r = score_run(rows, judge, workers=2)[0]
    exp = {"individual_scores": [2 / 3, 2 / 3, 2 / 3, 2 / 3, 0.0], "score": 2 / 3, "pass_at_n": 2 / 3,
           "mean_at_n": 8 / 15, "voting_at_n": 2 / 3}
    for k, v in exp.items():
        assert (r[k] == v) if not isinstance(v, list) else all(abs(a - b) < 1e-9 for a, b in zip(r[k], v)), (k, r[k], v)
    assert r["judge_correct"][1] == [True, False, True], r["judge_correct"][1]
    assert r["judge_blocked"] == ["3"] and r["judge_correct"][3] == [True, False, True], r["judge_correct"][3]
    assert r["judge_malformed"] == ["4"] and r["judge_answers"][4] == ["2", "dog", "red"], r["judge_answers"][4]
    assert "pbest_at_n" not in r and "best_or_pbest_at_n" not in r
    r2 = score_run([{**rows[0], "best_thread_idx": None, "pbest_thread_idx": 1, "best_or_pbest_at_n": 0.0}], judge, 2)[0]
    assert r2["score"] == 0.0 and r2["pbest_at_n"] == r2["best_or_pbest_at_n"] == 2 / 3, r2
    x = {"_gt": ["a", "b", "c"], "completions": ["t"], "individual_answers": [["a", "x", "y"]]}
    assert dual_verdict({**x, "individual_scores": [1 / 3]}, 0) == (["a", "x", "y"], [True, False, False])
    try:
        dual_verdict({**x, "individual_scores": [2 / 3]}, 0)
        raise AssertionError("ambiguous dual split not caught")
    except ValueError:
        pass
    assert parse_answers('```json\n{"answers": ["x", ""]}\n```', 2) == ["x", None]
    assert parse_answers('{"Answers": [null, "y"]}', 2) == [None, "y"]
    for bad, parse, n in (('{"answer": ["x"]}', parse_answers, 1), ('["tetrahedron"]', parse_answers, 1),
                          ('[null]', parse_answers, 1), ('{"correct": [true, false]}', parse_correct, 1),
                          ('{"correct": ["yes"]}', parse_correct, 1), ('not json', parse_answers, 1)):
        try:
            parse(bad, n)
            raise AssertionError(f"malformed reply not caught: {bad}")
        except Malformed:
            pass
    print("selftest ok:", {k: r[k] for k in exp})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dirs", nargs="*")
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--vertex-project", help="use Vertex AI in this Google Cloud project (default: Gemini API key)")
    ap.add_argument("--vertex-location", default="global")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    client, backend = gemini_client(a.vertex_project, a.vertex_location)
    incomplete = 0
    for d in a.run_dirs:
        res = json.load(open(os.path.join(d, "results.json")))
        judge = Judge(client, a.model, cache_path(d))
        try:
            rows = score_run(res, judge, a.workers)
        except IncompleteRun as e:
            incomplete += 1
            print(d, "INCOMPLETE", e, flush=True)
            continue
        s = summary(rows)
        json.dump({"model": a.model, "prompt_version": PROMPT_VERSION, "backend": backend, "blocked_rule": "dual", "malformed_rule": "dual",
                   "summary": s, "rows": rows},
                  open(os.path.join(d, "results_judge.json"), "w"), ensure_ascii=False)
        print(d, json.dumps({k: round(v, 1) if isinstance(v, float) else v for k, v in s.items()}), flush=True)
    if incomplete:
        raise SystemExit(f"{incomplete} run(s) incomplete")


if __name__ == "__main__":
    main()
