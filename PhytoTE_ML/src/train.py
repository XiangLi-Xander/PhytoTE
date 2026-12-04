"""Train traditional-ML TE models on handcrafted features + TPM.

Example:
    python -m src.train --data ../PhytoTE/data/te_combined.tsv \
        --output_dir runs/combined --models ridge random_forest hist_gbdt
"""
from __future__ import annotations

import argparse
import json
import os
import random
import time
from typing import Dict, List, Optional

import joblib
import numpy as np
import pandas as pd

from . import data as D
from . import models as M
from .metrics import regression_metrics


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train traditional-ML TE models")
    p.add_argument("--data", default="../PhytoTE/data/te_combined.tsv")
    p.add_argument("--output_dir", default="runs/combined")
    p.add_argument("--cache_dir", default="runs/.feature_cache")
    p.add_argument("--models", nargs="+", default=M.DEFAULT_MODELS)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--val_frac", type=float, default=0.15)
    p.add_argument("--test_frac", type=float, default=0.15)
    p.add_argument("--n_jobs", type=int, default=-1)
    p.add_argument("--no_reference", action="store_true", help="drop CAI/optimal-codon features")
    p.add_argument("--save_all", action="store_true", help="save every model (large)")
    return p.parse_args()


def _feature_importance(estimator, names: List[str]) -> Optional[np.ndarray]:
    model = estimator
    if hasattr(estimator, "named_steps"):
        model = estimator.named_steps.get("model", estimator)
        if hasattr(model, "coef_"):
            return np.abs(np.ravel(model.coef_))
        return None
    if hasattr(model, "feature_importances_"):
        return np.asarray(model.feature_importances_)
    return None


def train_models(
    df: pd.DataFrame,
    X: np.ndarray,
    names: List[str],
    model_names: List[str],
    seed: int = 42,
    n_jobs: int = -1,
    output_dir: Optional[str] = None,
    save_all: bool = False,
    info: Optional[Dict[str, object]] = None,
    verbose: bool = True,
) -> Dict[str, object]:
    """Fit every model, evaluate on valid/test, save best + reports.

    Returns a result dict with per-model metrics, the best model name and the
    test predictions of the best model.
    """
    tr = (df["split"] == "train").to_numpy()
    va = (df["split"] == "valid").to_numpy()
    te = (df["split"] == "test").to_numpy()
    y = df["TE"].to_numpy(np.float64)

    results: Dict[str, Dict[str, object]] = {}
    importances: Dict[str, np.ndarray] = {}
    test_preds: Dict[str, np.ndarray] = {}

    for name in model_names:
        t0 = time.time()
        estimator = M.build_model(name, seed=seed, n_jobs=n_jobs)
        estimator.fit(X[tr], y[tr])
        p_va = estimator.predict(X[va])
        p_te = estimator.predict(X[te])
        m_va = regression_metrics(y[va], p_va)
        m_te = regression_metrics(y[te], p_te)
        entry: Dict[str, object] = {
            "valid": m_va, "test": m_te, "fit_seconds": round(time.time() - t0, 1),
        }
        if "species" in df.columns:
            species_test = df["species"].to_numpy()[te]
            per_species = {}
            for sp in np.unique(species_test):
                mask = species_test == sp
                per_species[str(sp)] = regression_metrics(y[te][mask], p_te[mask])
            entry["test_per_species"] = per_species
        results[name] = entry
        test_preds[name] = p_te
        imp = _feature_importance(estimator, names)
        if imp is not None:
            importances[name] = imp
        if verbose:
            print(
                f"[{name:<14}] val spearman={m_va['spearman']:.4f} "
                f"pearson={m_va['pearson']:.4f} | "
                f"test spearman={m_te['spearman']:.4f} pearson={m_te['pearson']:.4f} "
                f"r2={m_te['r2']:.4f} rmse={m_te['rmse']:.4f} ({entry['fit_seconds']}s)"
            )

    best = max(model_names, key=lambda n: results[n]["valid"]["spearman"])
    if verbose:
        print(f"[train] best model by valid spearman: {best}")

    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
        best_est = M.build_model(best, seed=seed, n_jobs=n_jobs)
        best_est.fit(X[tr], y[tr])
        joblib.dump(best_est, os.path.join(output_dir, "best.joblib"))
        if save_all:
            for name in model_names:
                est = M.build_model(name, seed=seed, n_jobs=n_jobs)
                est.fit(X[tr], y[tr])
                joblib.dump(est, os.path.join(output_dir, f"model_{name}.joblib"))

        meta = {
            "model": best,
            "feature_names": names,
            "use_reference": bool(info and info.get("cai_w") is not None),
            "cai_w": None if not info or info.get("cai_w") is None
            else np.asarray(info["cai_w"]).tolist(),
            "is_opt": None if not info or info.get("is_opt") is None
            else np.asarray(info["is_opt"]).astype(int).tolist(),
            "n_features": len(names),
            "val_metrics": results[best]["valid"],
            "test_metrics": results[best]["test"],
        }
        with open(os.path.join(output_dir, "meta.json"), "w", encoding="utf-8") as fh:
            json.dump(meta, fh, indent=2)
        with open(os.path.join(output_dir, "metrics.json"), "w", encoding="utf-8") as fh:
            json.dump(results, fh, indent=2)

        if best in importances:
            order = np.argsort(importances[best])[::-1]
            pd.DataFrame(
                {"feature": [names[i] for i in order], "importance": importances[best][order]}
            ).to_csv(os.path.join(output_dir, f"feature_importance_{best}.csv"), index=False)

        pred_df = pd.DataFrame({"tx_id": df.loc[te, "tx_id"].to_numpy(),
                                "predicted_TE": test_preds[best],
                                "TE": y[te]})
        if "species" in df.columns:
            pred_df.insert(0, "species", df.loc[te, "species"].to_numpy())
        pred_df.to_csv(os.path.join(output_dir, "predictions_test.tsv"), sep="\t", index=False)

        rows = []
        for name in model_names:
            rows.append({
                "model": name,
                "val_spearman": results[name]["valid"]["spearman"],
                "val_pearson": results[name]["valid"]["pearson"],
                "test_spearman": results[name]["test"]["spearman"],
                "test_pearson": results[name]["test"]["pearson"],
                "test_r2": results[name]["test"]["r2"],
                "test_rmse": results[name]["test"]["rmse"],
                "fit_seconds": results[name]["fit_seconds"],
            })
        pd.DataFrame(rows).sort_values("test_spearman", ascending=False).to_csv(
            os.path.join(output_dir, "summary.tsv"), sep="\t", index=False
        )

    return {"results": results, "best": best, "test_predictions": test_preds[best],
            "test_preds_all": test_preds, "importances": importances}


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    df = D.resolve_splits(
        D.load_table(args.data, for_training=True),
        val_frac=args.val_frac, test_frac=args.test_frac, seed=args.seed,
    )
    counts = df["split"].value_counts().to_dict()
    print(f"[train] rows: {counts}")

    base = D.build_base_features(df, cache_dir=args.cache_dir)
    X, names, info = D.build_design(df, base, use_reference=not args.no_reference)
    print(f"[train] features: {X.shape[1]} (reference={not args.no_reference})")

    train_models(
        df, X, names, args.models, seed=args.seed, n_jobs=args.n_jobs,
        output_dir=args.output_dir, save_all=args.save_all, info=info,
    )
    print(f"[train] artifacts in {args.output_dir}")


if __name__ == "__main__":
    main()
