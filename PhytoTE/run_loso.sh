#!/usr/bin/env bash
# Leave-one-species-out (LOSO) with a SHARED WORK QUEUE across two GPUs.
#
# A single fold list is handed to two workers (one per GPU); whichever GPU is
# free grabs the next fold, so neither GPU sits idle while folds remain.
#
#   bash run_loso.sh                                   # 8 species (default)
#   HOLDOUT="osa osaind" bash run_loso.sh              # just the two rice labels
#
# The two workers start as soon as their GPU is free.  If a prior ablation run
# is still training (its directory exists but has no train_summary.json), the
# worker waits for it; on a fresh checkout both workers start immediately.
# Logs in runs/loso/.
set -uo pipefail
cd "$(dirname "$0")"

PY="${PY:-python}"
HOLDOUT="${HOLDOUT:-bna cre gmx osa osaind sbi sly tae}"
WORK="${WORK:-runs/loso}"
EPOCHS="${EPOCHS:-0}"
DEADLINE=$(( $(date +%s) + 3*24*3600 ))

mkdir -p "$WORK"
read -r -a FOLDS <<< "$HOLDOUT"
N=${#FOLDS[@]}
rm -rf "$WORK/.lock"; echo 0 > "$WORK/.next"

log() { echo "[loso-run] $*  $(date '+%F %T')"; }
log "queued; ${N} folds: ${FOLDS[*]}"

wait_file() {
  while [ ! -f "$1" ]; do
    if [ "$(date +%s)" -ge "$DEADLINE" ]; then log "TIMEOUT waiting for $1"; return 1; fi
    sleep 120
  done
  return 0
}

# Atomically take the next fold index (mkdir acts as the lock).
take_next() {
  local lock="$WORK/.lock"
  while ! mkdir "$lock" 2>/dev/null; do sleep 2; done
  local n; n=$(cat "$WORK/.next" 2>/dev/null || echo 0)
  if [ "$n" -ge "$N" ]; then echo -1; else echo "$n"; echo $((n + 1)) > "$WORK/.next"; fi
  rmdir "$lock"
}

worker() {
  local gpu="$1" name="$2"
  local wlog="$WORK/$name.log"; : > "$wlog"
  echo "[$name] start on GPU$gpu  $(date '+%F %T')" >> "$wlog"
  while :; do
    local i; i=$(take_next)
    [ "$i" = "-1" ] && break
    local tag="${FOLDS[$i]}"
    echo "[$name] === fold $i/$((N-1)) = $tag  $(date '+%F %T') ===" >> "$wlog"
    CUDA_VISIBLE_DEVICES="$gpu" "$PY" -u scripts/eval_loso.py \
        --holdout "${FOLDS[@]}" --shard "$i" --nshards 999 \
        --epochs "$EPOCHS" --work "$WORK" >> "$wlog" 2>&1 \
        || echo "[$name] WARN fold $tag failed" >> "$wlog"
  done
  echo "[$name] DONE  $(date '+%F %T')" >> "$wlog"
}

# GPU0 worker: wait only if a prior ablation run is still in progress.
for r in ablate_expression ablate_markers; do
  if [ -d "runs/$r" ] && [ ! -f "runs/$r/train_summary.json" ]; then
    log "waiting for prior run $r"
    wait_file "runs/$r/train_summary.json" || true
  fi
done
log "GPU0 free -> worker_gpu0 starts"
worker 0 worker_gpu0 &
W0=$!

# GPU1 worker: wait only if ablate_sequence is still in progress.
for r in ablate_sequence; do
  if [ -d "runs/$r" ] && [ ! -f "runs/$r/train_summary.json" ]; then
    log "waiting for prior run $r"
    wait_file "runs/$r/train_summary.json" || true
  fi
done
log "GPU1 free -> worker_gpu1 starts"
worker 1 worker_gpu1 &
W1=$!

wait $W0; log "worker_gpu0 done"
wait $W1; log "worker_gpu1 done"

# predicted-vs-measured TE scatters into Fig 3
"$PY" figs/make_fig3_loso.py --loso-dir "$WORK" > "$WORK/loso_fig3.log" 2>&1 \
    || log "WARN fig3 LOSO scatter failed"

# merge per-fold summaries into one table
first=$(ls "$WORK"/loso_summary_shard*.tsv 2>/dev/null | head -1)
if [ -n "$first" ]; then
  head -1 "$first" > "$WORK/loso_summary.tsv"
  tail -n +2 -q "$WORK"/loso_summary_shard*.tsv >> "$WORK/loso_summary.tsv"
  log "merged -> $WORK/loso_summary.tsv"
fi

log "DONE"
[ -f "$WORK/loso_summary.tsv" ] && cat "$WORK/loso_summary.tsv"
