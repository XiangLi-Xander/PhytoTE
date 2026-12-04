#!/usr/bin/env bash
# One-command setup + demo on a fresh machine.
#
#   bash quickstart.sh                 # create .venv, install deps, run demo
#   PYTHON=/path/to/python3 bash quickstart.sh
#   DEVICE=cuda bash quickstart.sh     # use a GPU
#
# Already have the dependencies? Skip the heavy install:
#   PHYTOTE_NO_VENV=1 PHYTOTE_NO_INSTALL=1 bash quickstart.sh
set -euo pipefail

cd "$(dirname "$0")"

BASE_PY="${PYTHON:-python3}"
if [[ "${PHYTOTE_NO_VENV:-0}" != "1" ]]; then
  if [[ ! -d .venv ]]; then
    echo "[quickstart] creating .venv with $BASE_PY"
    "$BASE_PY" -m venv .venv
  fi
  # shellcheck disable=SC1091
  source .venv/bin/activate
fi

export PY="${PY:-python}"
if [[ "${PHYTOTE_NO_INSTALL:-0}" != "1" ]]; then
  echo "[quickstart] installing dependencies (torch is large on first run)"
  "$PY" -m pip install --upgrade pip
  "$PY" -m pip install -r requirements.txt
fi

bash run_demo.sh
