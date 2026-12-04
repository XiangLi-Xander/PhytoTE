#!/usr/bin/env bash
# Extra ablation: remove the 29 marker TPM condition features (use_markers=false).
# Runs on GPU0; if a previous ablate_expression run is still training, waits for it.
set -uo pipefail
cd "$(dirname "$0")"
PY="${PY:-python}"
export CUDA_VISIBLE_DEVICES=0
mkdir -p runs
log() { echo "[markers] $*  $(date '+%F %T')"; }

# Only wait if the expression ablation has been started but not finished
# (the original multi-run queue).  On a fresh checkout, start immediately.
if [ -d runs/ablate_expression ] && [ ! -f runs/ablate_expression/train_summary.json ]; then
  log "waiting for ablate_expression to finish"
  while [ ! -f runs/ablate_expression/train_summary.json ]; do sleep 120; done
fi
log "train ablate_markers"
"$PY" -u -m src.train --config config/ablate_markers.yml --output_dir runs/ablate_markers \
    > runs/ablate_markers.train.log 2>&1 || log "WARN train failed"
log "report ablate_markers"
"$PY" scripts/report_run.py --run runs/ablate_markers > runs/ablate_markers.report.log 2>&1 \
    || log "WARN report failed"
log "DONE"
