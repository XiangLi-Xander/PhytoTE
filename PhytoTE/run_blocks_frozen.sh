#!/usr/bin/env bash
# Frozen-backbone run only (no full fine-tune), block budget 60/220/60.
# Waits for the BERT cache to finish, then trains + reports.
#
#   setsid nohup bash run_blocks_frozen.sh > logs/blocks_frozen.log 2>&1 &
set -euo pipefail
cd "$(dirname "$0")"

PY="${PY:-python}"
export CUDA_VISIBLE_DEVICES="${GPUS:-0}"
CACHE=data/bert_cache_blocks
RUN=runs/block_final_markers
mkdir -p logs

echo "[frozen] start $(date -Is)"

if [ ! -f "$CACHE/index.npz" ]; then
  echo "[frozen] waiting for cache index ($CACHE/index.npz) ..."
  while [ ! -f "$CACHE/index.npz" ]; do
    if ! pgrep -f "build_bert_cache.py --config config/block_final_markers.yml" >/dev/null; then
      echo "[frozen] cache builder is gone but index.npz is missing" >&2
      exit 1
    fi
    sleep 60
  done
fi
echo "[frozen] cache ready $(date -Is)"

"$PY" -u -m src.train --config config/block_final_markers.yml --output_dir "$RUN"
"$PY" scripts/report_run.py --run "$RUN"
echo "[frozen] done $(date -Is)"
