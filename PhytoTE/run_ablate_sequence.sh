#!/usr/bin/env bash
# New ablation "ablate_sequence": remove ALL mRNA sequence information and
# predict TE from abundance only (the gene's own TPM + the 29-gene marker TPM
# panel, PCA-8).  Implemented via model.use_sequence=false (see config).
#
# Runs on GPU0 by default; set GPUS=1 to use another card.
#
#   GPUS=0 bash run_ablate_sequence.sh
set -uo pipefail
cd "$(dirname "$0")"

PY="${PY:-python}"
export CUDA_VISIBLE_DEVICES="${GPUS:-0}"
mkdir -p runs

log() { echo "[seq-abl] $*  $(date '+%F %T')"; }
log "training ablate_sequence on GPU${CUDA_VISIBLE_DEVICES}"

"$PY" -u -m src.train --config config/ablate_sequence.yml --output_dir runs/ablate_sequence \
    > runs/ablate_sequence.train.log 2>&1 || log "WARN train failed"

log "report ablate_sequence"
"$PY" scripts/report_run.py --run runs/ablate_sequence > runs/ablate_sequence.report.log 2>&1 \
    || log "WARN report failed"

log "DONE"
