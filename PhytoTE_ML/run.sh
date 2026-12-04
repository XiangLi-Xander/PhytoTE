#!/usr/bin/env bash
# Convenience wrapper for the PhytoTE_ML traditional-ML pipeline.
#
#   PYTHON=/path/to/python ./run.sh train
#   PYTHON=... ./run.sh analyze
#   PYTHON=... ./run.sh loso
#   PYTHON=... ./run.sh predict --input ../legacy/PhytoTE_v1/data/te_combined.tsv
#
# Threads are capped so CPU-only jobs stay polite on shared machines.
set -euo pipefail

PYTHON="${PYTHON:-python}"
MODE="${1:-train}"
shift || true

export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-8}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-8}"
export NUMEXPR_NUM_THREADS="${NUMEXPR_NUM_THREADS:-8}"

case "$MODE" in
  train)
    "$PYTHON" -m src.train --data "${DATA:-../legacy/PhytoTE_v1/data/te_combined.tsv}" \
      --output_dir "${OUT:-runs/combined}" "$@"
    ;;
  analyze)
    "$PYTHON" -m src.analyze --data "${DATA:-../legacy/PhytoTE_v1/data/te_combined.tsv}" \
      --out_dir "${OUT:-results}" "$@"
    ;;
  figures)
    "$PYTHON" -m src.make_figures --data_dir "${OUT:-results}/data" \
      --out_dir "${OUT:-results}" "$@"
    ;;
  loso)
    "$PYTHON" -m src.run_loso --loso_dir "${LOSO:-../legacy/PhytoTE_v1/data/loso}" \
      --output_dir "${OUT:-runs/loso}" "$@"
    ;;
  predict)
    "$PYTHON" -m src.predict --output_dir "${OUT:-runs/combined}" "$@"
    ;;
  *)
    echo "usage: run.sh {train|analyze|figures|loso|predict} [args...]" >&2
    exit 1
    ;;
esac
