#!/usr/bin/env bash
# Retrain the five Fig-3B component ablations with the block budget so that
# Fig 3B is strictly aligned with the new main model.
#
# Waits for the Fig 5A-C scans to finish, then runs two jobs at a time
# (one per GPU), reports each, and finally promotes the runs to the canonical
# names used by the figure scripts.
#
#   setsid nohup bash run_block_ablations.sh > logs/block_ablations.log 2>&1 &
set -uo pipefail
cd "$(dirname "$0")"

PY="${PY:-python}"
export PYTHONUNBUFFERED=1
mkdir -p logs

echo "[ablations] start $(date -Is)"
echo "[ablations] waiting for Fig5 scans / tpm to finish ..."
while pgrep -f "codon_type_scan.py|region_partition_equal_window.py|fig5_kozak_negative_control.py" >/dev/null; do
  sleep 300
done
echo "[ablations] GPUs free, starting $(date -Is)"

run_one() {  # gpu, config, run_dir
  local gpu=$1 cfg=$2 run=$3 tag
  tag=$(basename "$run")
  echo "[ablations] $tag on GPU$gpu  $(date -Is)"
  CUDA_VISIBLE_DEVICES=$gpu "$PY" -u -m src.train --config "$cfg" --output_dir "$run" \
      > "logs/${tag}.train.log" 2>&1
  local rc=$?
  echo "[ablations] $tag train rc=$rc  $(date -Is)" | tee -a "logs/${tag}.train.log"
  [ $rc -eq 0 ] && "$PY" scripts/report_run.py --run "$run" >> "logs/${tag}.train.log" 2>&1
  echo "[ablations] $tag done  $(date -Is)"
}

(
  run_one 0 config/block_ablate_context.yml    runs/block_ablate_context
  run_one 0 config/block_ablate_expression.yml runs/block_ablate_expression
  run_one 0 config/block_ablate_sequence.yml   runs/block_ablate_sequence
) &
PID0=$!

(
  run_one 1 config/block_ablate_abundance.yml  runs/block_ablate_abundance
  run_one 1 config/block_ablate_markers.yml    runs/block_ablate_markers
) &
PID1=$!

wait $PID0 $PID1

echo "[ablations] promoting runs $(date -Is)"
mkdir -p runs/_oldbudget_20261119
for n in context abundance expression markers sequence; do
  if [ -d "runs/ablate_$n" ] && [ ! -d "runs/_oldbudget_20261119/ablate_$n" ]; then
    mv "runs/ablate_$n" "runs/_oldbudget_20261119/ablate_$n"
  fi
  if [ -d "runs/block_ablate_$n" ]; then
    mv "runs/block_ablate_$n" "runs/ablate_$n"
  fi
done
echo "[ablations] all done $(date -Is)"
