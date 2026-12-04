#!/usr/bin/env bash
# Fig 5A-C on all Arabidopsis genes in GSE104028|col0aseq.
# Codon/region: all 11,770 genes in the condition.
# Kozak: all genes with a model-visible 5'UTR (block budget: last 60 nt are
#        always visible, so the old 6-150 nt filter no longer applies).
#
#   RUN=runs/final_main_markers bash scripts/run_fig5_all_ath.sh
set -u
cd "$(dirname "$0")/.."
ROOT=$PWD
PY="${PY:-python}"
PAPER="${PAPER:-figures}"
BASE=runs/fig5_all_ath
RUN=${RUN:-runs/final_main_markers}
RUN_ABS="$ROOT/$RUN"
mkdir -p "$BASE"/{codon,region,koz,s4,logs}

echo "[start] $(date -Is) run=$RUN"

# codon chunks on GPU 0, region chunks on GPU 1
(
  for f in "$BASE"/chunks/all/chunk_*.tsv; do
    n=$(basename "$f" .tsv)
    out="$BASE/codon/$n"
    if [ -s "$out/scan.tsv" ]; then echo "[codon] skip $n"; continue; fi
    echo "[codon] $n $(date -Is)"
    CUDA_VISIBLE_DEVICES=0 "$PY" scripts/codon_type_scan.py \
      --run-dir "$RUN_ABS" \
      --gene-list "$f" --out-dir "$out" --device cuda \
      --batch-size 64 --threads 4 >> "$BASE/logs/codon.log" 2>&1
  done
) &
PID_CODON=$!

(
  for f in "$BASE"/chunks/all/chunk_*.tsv; do
    n=$(basename "$f" .tsv)
    out="$BASE/region/$n"
    if [ -s "$out/region_partition_raw.tsv" ]; then echo "[region] skip $n"; continue; fi
    echo "[region] $n $(date -Is)"
    CUDA_VISIBLE_DEVICES=1 "$PY" scripts/region_partition_equal_window.py \
      --run-dir "$RUN_ABS" \
      --gene-list "$f" --n-genes 2000 --out-dir "$out" --device cuda \
      --reps 3 --batch-size 64 >> "$BASE/logs/region.log" 2>&1
  done
) &
PID_REGION=$!

wait "$PID_REGION"

# Kozak all positions (canonical + distal controls) on GPU 1
(
  for f in "$BASE"/chunks/kozak/chunk_*.tsv; do
    n=$(basename "$f" .tsv)
    out="$BASE/koz/$n"
    if [ -s "$out/all_positions.tsv" ]; then echo "[kozak] skip $n"; continue; fi
    echo "[kozak] $n $(date -Is)"
    cd "$PAPER/figures"
    CUDA_VISIBLE_DEVICES=1 "$PY" scripts/fig5_kozak_negative_control.py \
      --run-dir "$RUN_ABS" \
      --mutations "$OLDPWD/$f" --positions all --device cuda \
      --batch-size 64 --out "$OLDPWD/$out/all_positions.tsv" \
      >> "$OLDPWD/$BASE/logs/kozak.log" 2>&1
    cd - >/dev/null
  done
) &
PID_KOZAK=$!

wait "$PID_CODON"
wait "$PID_KOZAK"

echo "[chunks done] $(date -Is)"
