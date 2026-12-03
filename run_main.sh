#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

PY=.venv/bin/python
[ -x "$PY" ] || PY=python

DEVICE=${DEVICE:-cuda:0}
for ds in alfa basic; do
  echo "===== $ds ====="
  "$PY" main.py --dataset "$ds" --device "$DEVICE" --train-ratio 0.7
done
