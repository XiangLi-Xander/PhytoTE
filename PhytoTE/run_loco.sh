#!/usr/bin/env bash
# Leave-condition-out evaluation of the matrix pipeline (plan A).
#
#   FOLDS="0 1 2 3 4" EPOCHS=15 bash run_loco.sh
#   GPUS=0,1 FOLDS="0 1" EPOCHS=20 bash run_loco.sh
set -euo pipefail
cd "$(dirname "$0")"

PY="${PY:-python}"
FOLDS="${FOLDS:-0}"
EPOCHS="${EPOCHS:-15}"
export CUDA_VISIBLE_DEVICES="${GPUS:-0}"

echo "[run_loco] folds=${FOLDS} epochs=${EPOCHS} GPUs=${CUDA_VISIBLE_DEVICES}"
"${PY}" -u scripts/eval_loco.py --folds ${FOLDS} --n-folds 5 --epochs "${EPOCHS}"
