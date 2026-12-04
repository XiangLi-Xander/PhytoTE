"""Compare the PhytoTE_ML model zoo on the paper's evaluation protocol.

Fit each candidate on **train+valid** and evaluate on the held-out **test** split
(this reproduces the file ``figures/fig2_ml_baseline/panels/model_comparison.tsv``
used for paper Fig 2A; the hist_gbdt row matches the metrics reported for the
baseline everywhere else in Fig 2: Spearman 0.554, R^2 0.383).

Run from this directory:
    PYTHONPATH=. python compare_models.py
"""
import numpy as np
import pandas as pd

from src import data as D, models as M
from src.metrics import regression_metrics

DATA = "../PhytoTE/data/te_combined.tsv"
OUT = "../PhytoTE_paper/figures/fig2_ml_baseline/panels/model_comparison.tsv"
MODELS = ["ridge", "random_forest", "extra_trees", "hist_gbdt"]

df = D.load_table(DATA, for_training=True)
df = D.resolve_splits(df, val_frac=0.15, test_frac=0.15, seed=42)
base = D.build_base_features(df, cache_dir="runs/.feature_cache")
X, names, info = D.build_design(df, base, use_reference=True)
y = df["TE"].to_numpy(np.float64)
fit = df["split"].isin(["train", "valid"]).to_numpy()
te = (df["split"] == "test").to_numpy()
print(f"[cmp] features={X.shape[1]} fit={fit.sum()} test={te.sum()}")

rows = []
for name in MODELS:
    est = M.build_model(name, seed=42, n_jobs=-1)
    est.fit(X[fit], y[fit])
    p = est.predict(X[te])
    m = regression_metrics(y[te], p)
    mae = float(np.abs(y[te] - p).mean())
    print(f"[cmp] {name:<14} spearman={m['spearman']:.4f} pearson={m['pearson']:.4f} "
          f"r2={m['r2']:.4f} mae={mae:.4f} rmse={m['rmse']:.4f} mse={m['mse']:.4f}")
    rows.append(dict(model=name, test_spearman=m["spearman"], test_pearson=m["pearson"],
                     test_r2=m["r2"], test_mae=mae, test_rmse=m["rmse"], test_mse=m["mse"]))

pd.DataFrame(rows).sort_values("test_spearman", ascending=False).to_csv(OUT, sep="\t", index=False)
print(f"[cmp] wrote {OUT}")
