#!/usr/bin/env bash
# Full-data run of the PhytoTE marker model inside PhytoTE, then full
# metrics (Fig-3 style). Detached; survives logout.
#
#   GPUS=0 bash run_full.sh
set -euo pipefail
cd "$(dirname "$0")"

PY="${PY:-python}"
export CUDA_VISIBLE_DEVICES="${GPUS:-0}"
RUN="${RUN:-runs/final_main_markers}"
CFG="${CFG:-config/final_main_markers.yml}"

mkdir -p "$(dirname "$RUN")"
echo "[run_full] training -> $RUN  (config $CFG, GPU $CUDA_VISIBLE_DEVICES)"
setsid nohup env PYTHONUNBUFFERED=1 "$PY" -u -m src.train \
  --config "$CFG" --output_dir "$RUN" \
  > "${RUN}.train.log" 2>&1 < /dev/null &

echo "[run_full] training started; follow with: tail -f ${RUN}.train.log"
echo "[run_full] after it finishes run:  python scripts/report_run.py --run $RUN"
