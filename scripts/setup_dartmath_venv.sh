#!/usr/bin/env bash
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV="${1:-$REPO/.venv-dartmath}"

if [ ! -x "$VENV/bin/python" ]; then
    python3 -m venv "$VENV"
fi
"$VENV/bin/pip" install -q --upgrade pip
"$VENV/bin/pip" install -q --extra-index-url https://pypi.org/simple sympy "antlr4-python3-runtime==4.11.1" pebble tqdm

echo "venv ready: $VENV"
echo '{"items": [{"ref": "\\frac{1}{2}", "pred": "0.5"}]}' \
    | "$VENV/bin/python" -I "$REPO/lace/eval/dart_verify.py" --worker
