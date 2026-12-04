#!/usr/bin/env bash
# Fine-tune the main model with the mRNABERT backbone unfrozen.
#
# The main run (runs/final_main_markers) was trained with the backbone frozen
# and early-stopped after validation R^2 saturated (~epoch 35, stop at 43).
# This run resumes from that best checkpoint and sets train.freeze_epochs=0,
# so the backbone is trainable from epoch 1:
#
#   head       lr = 2e-4
#   backbone   lr = 1e-5
#
# After training it writes the usual report and a parameter-drift table
# (report/param_delta.tsv) comparing the starting checkpoint with last.pt.
#
#   bash run_finetune.sh                 # detached; logs in runs/finetune_main_markers.run.log
#   FOREGROUND=1 bash run_finetune.sh    # run in the foreground
#   GPUS=1 RESUME=... RUN=... bash run_finetune.sh
set -euo pipefail
cd "$(dirname "$0")"

PY="${PY:-python}"
export CUDA_VISIBLE_DEVICES="${GPUS:-0}"
RUN="${RUN:-runs/finetune_main_markers}"
CFG="${CFG:-config/finetune_main_markers.yml}"
RESUME="${RESUME:-runs/final_main_markers/best.pt}"

if [ ! -f "$RESUME" ]; then
  echo "[finetune] missing resume checkpoint: $RESUME" >&2
  echo "[finetune] run run_full.sh first, or set RESUME=/path/to/best.pt" >&2
  exit 1
fi
mkdir -p "$RUN"

if [ "${FOREGROUND:-0}" = "1" ]; then
  echo "[finetune] training -> $RUN (GPU $CUDA_VISIBLE_DEVICES, resume $RESUME)"
  "$PY" -u -m src.train --config "$CFG" --output_dir "$RUN" --resume "$RESUME"
  "$PY" scripts/report_run.py --run "$RUN"
  "$PY" scripts/compare_checkpoints.py \
      --before "$RESUME" --after "$RUN/last.pt" \
      --out "$RUN/report/param_delta.tsv" \
      --summary-json "$RUN/report/param_delta_summary.json"
else
  export PY RUN CFG RESUME
  setsid nohup env PYTHONUNBUFFERED=1 bash -c '
    "$PY" -u -m src.train --config "$CFG" --output_dir "$RUN" --resume "$RESUME" || exit 1
    "$PY" scripts/report_run.py --run "$RUN"
    "$PY" scripts/compare_checkpoints.py \
        --before "$RESUME" --after "$RUN/last.pt" \
        --out "$RUN/report/param_delta.tsv" \
        --summary-json "$RUN/report/param_delta_summary.json"
  ' > "$RUN.run.log" 2>&1 < /dev/null &
  echo "[finetune] started; follow with: tail -f $RUN.run.log"
  echo "[finetune] after it finishes, see $RUN/report/param_delta.summary.tsv"
fi
