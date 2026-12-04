#!/usr/bin/env bash
# Remaining component ablation, sequential on GPU0:
#   ablate_expression
# Each run is followed by its full report.
set -uo pipefail
cd "$(dirname "$0")"
PY="${PY:-python}"
export CUDA_VISIBLE_DEVICES=0
mkdir -p runs
log() { echo "[1gpu] $*  $(date '+%F %T')"; }

for r in ablate_expression; do
  log "train $r"
  "$PY" -u -m src.train --config "config/$r.yml" --output_dir "runs/$r" \
      > "runs/$r.train.log" 2>&1 || { log "WARN $r train failed"; continue; }
  log "report $r"
  "$PY" scripts/report_run.py --run "runs/$r" > "runs/$r.report.log" 2>&1 \
      || log "WARN $r report failed"
done
log "DONE remaining ablations"
