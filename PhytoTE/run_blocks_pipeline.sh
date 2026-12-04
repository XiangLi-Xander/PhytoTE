#!/usr/bin/env bash
# Retrain PhytoTE with the front/middle/back sequence budget (2026-11-19).
#
# Budget: 5'UTR 3x60 nt + CDS 3x220 codons + 3'UTR 3x60 nt = 1024 tokens.
# Steps: 1) frozen-backbone cache, 2) 60-epoch frozen run, 3) 8-epoch full
#        fine-tune resumed from (2), 4) reports/predictions for both.
#
#   setsid nohup bash run_blocks_pipeline.sh > logs/blocks_pipeline.log 2>&1 &
set -euo pipefail
cd "$(dirname "$0")"

PY="${PY:-python}"
export CUDA_VISIBLE_DEVICES="${GPUS:-0}"
CACHE=data/bert_cache_blocks
RUN_FROZEN=runs/block_final_markers
RUN_FT=runs/block_finetune_markers
mkdir -p logs

echo "[pipeline] start $(date -Is)"

if [ ! -f "$CACHE/index.npz" ]; then
  echo "[pipeline] step 1/4: build BERT cache -> $CACHE  $(date -Is)"
  "$PY" -u scripts/build_bert_cache.py \
      --config config/block_final_markers.yml \
      --out-dir "$CACHE" --batch-size 16
else
  echo "[pipeline] step 1/4: cache already present, skipping"
fi

echo "[pipeline] step 2/4: frozen-backbone training -> $RUN_FROZEN  $(date -Is)"
"$PY" -u -m src.train --config config/block_final_markers.yml \
    --output_dir "$RUN_FROZEN"
"$PY" scripts/report_run.py --run "$RUN_FROZEN"

# Full fine-tune is intentionally skipped (2026-11-19): the frozen-backbone
# model is the one used downstream.
echo "[pipeline] done (frozen only) $(date -Is)"
