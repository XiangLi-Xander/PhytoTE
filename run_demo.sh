#!/usr/bin/env bash
# Smoke test: matrix -> matrix TE prediction (PhytoTE) + traditional-ML baseline.
#
#   PY=/path/to/python bash run_demo.sh
#   PY=/path/to/python DEVICE=cuda bash run_demo.sh
set -euo pipefail

PY="${PY:-python}"
DEVICE="${DEVICE:-cpu}"
ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"

echo "== PhytoTE (deep model) =="
"$PY" PhytoTE/scripts/predict_matrix.py \
  --output_dir weights/final_main_markers \
  --sequences examples/demo_sequences.tsv \
  --tpm examples/demo_tpm.tsv \
  --markers examples/demo_markers.tsv \
  --out examples/demo_predicted_te.tsv \
  --device "$DEVICE"

"$PY" - <<'PY'
import numpy as np
import pandas as pd

pred = pd.read_csv("examples/demo_predicted_te.tsv", sep="\t", index_col=0).iloc[:, 0]
true = (
    pd.read_csv("examples/demo_truth.tsv", sep="\t", index_col=0)
    .iloc[:, 0]
    .reindex(pred.index)
)
print(f"[PhytoTE] {len(pred)} genes scored")
print(f"[PhytoTE] Pearson r = {np.corrcoef(pred, true)[0, 1]:.4f}")
print(f"[PhytoTE] RMSE      = {np.sqrt(np.mean((pred - true) ** 2)):.4f}")
print("[PhytoTE] output -> examples/demo_predicted_te.tsv")
PY

if [[ -f weights/ml_baseline/best.joblib ]]; then
  echo "== PhytoTE_ML (hist-GBDT baseline) =="
  ( cd PhytoTE_ML && "$PY" -m src.predict \
      --output_dir ../weights/ml_baseline \
      --input ../examples/demo_ml_input.tsv \
      --output ../examples/demo_ml_predicted.tsv )
  "$PY" - <<'PY'
import numpy as np
import pandas as pd

df = pd.read_csv("examples/demo_ml_predicted.tsv", sep="\t")
print(f"[PhytoTE_ML] Pearson r = {np.corrcoef(df.predicted_TE, df.TE)[0, 1]:.4f}")
print(f"[PhytoTE_ML] RMSE      = {np.sqrt(np.mean((df.predicted_TE - df.TE) ** 2)):.4f}")
print("[PhytoTE_ML] output -> examples/demo_ml_predicted.tsv")
PY
fi
