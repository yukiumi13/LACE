# Vendored: TALE-Suite `tales` package

Source: https://github.com/microsoft/tale-suite (MIT, see LICENSE), copied with
`git archive 513579ed tales LICENSE`. The paper's TextWorldCook runs used a fork that only
changed `tales.agent.register`, which LACE does not call.

Files are **unmodified — do not edit them**. To update, re-copy from a pinned commit and
bump the hash above.

## Why it is here

`lace/train/agent/tale_env.py` and `lace/eval/tale_agent.py` `import tales` (it registers
`tales/TWXCookingWorld-v0` with gymnasium). Put this directory on `PYTHONPATH`
(`export PYTHONPATH=$PWD/third_party/tale_suite:$PYTHONPATH`).

Only TextWorldExpress is needed (`textworld-express` + `py4j`, pinned in the `agent` extra of
`pyproject.toml`; it needs a Java runtime).
`tales/__init__.py` imports every task and skips the ones whose framework is missing with a
warning (jericho, scienceworld, alfworld), so those warnings are expected.
