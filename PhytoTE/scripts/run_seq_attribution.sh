#!/usr/bin/env bash
# Exploratory Fig. 4 sequence-attribution run.
# 4 shards per task, 20 CPU threads each (80 threads total on this 88-core box).
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python}
OUT=${OUT:-runs/seq_attribution}
SHARDS=${SHARDS:-4}
NSAT=${NSAT:-12}

mkdir -p "$OUT"
for task in region codon saturation; do
  echo "[driver] task=$task $(date '+%F %T')"
  for k in $(seq 0 $((SHARDS - 1))); do
    "$PY" scripts/seq_attribution.py \
      --task "$task" --shard "$k" --nshards "$SHARDS" \
      --n-region 200 --n-codon 60 --n-saturation "$NSAT" \
      --reps 3 --batch-size 32 --threads 20 --out-dir "$OUT" \
      > "$OUT/${task}.shard${k}.log" 2>&1 &
  done
  wait
  echo "[driver] task=$task done $(date '+%F %T')"
done

"$PY" scripts/seq_attribution.py --task summarize --out-dir "$OUT" \
  > "$OUT/summarize.log" 2>&1
echo "[driver] all done $(date '+%F %T')"
