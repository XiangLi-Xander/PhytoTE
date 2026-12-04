"""Predict TE with a trained traditional-ML model.

Example:
    python -m src.predict --output_dir runs/combined \
        --input ../PhytoTE/data/te_combined.tsv --output runs/combined/predictions.tsv
"""
from __future__ import annotations

import argparse
import json
import os

import joblib
import numpy as np
import pandas as pd

from . import data as D


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Predict TE from handcrafted features")
    p.add_argument("--output_dir", default="runs/combined", help="dir with best.joblib + meta.json")
    p.add_argument("--input", required=True)
    p.add_argument("--output", default=None)
    p.add_argument("--cache_dir", default="runs/.feature_cache")
    p.add_argument("--limit", type=int, default=0, help="predict only the first N rows")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    meta_path = os.path.join(args.output_dir, "meta.json")
    with open(meta_path, "r", encoding="utf-8") as fh:
        meta = json.load(fh)

    model = joblib.load(os.path.join(args.output_dir, "best.joblib"))

    has_te = True
    try:
        df = D.load_table(args.input, for_training=True)
    except ValueError:
        has_te = False
        df = D.load_table(args.input, for_training=False)
    if args.limit:
        df = df.head(args.limit).reset_index(drop=True)

    base = D.build_base_features(df, cache_dir=args.cache_dir)
    cai_w = np.asarray(meta["cai_w"], dtype=np.float64) if meta.get("cai_w") else None
    is_opt = np.asarray(meta["is_opt"], dtype=bool) if meta.get("is_opt") else None
    X, names, _ = D.build_design(
        df, base, use_reference=meta.get("use_reference", True), cai_w=cai_w, is_opt=is_opt
    )
    if names != meta["feature_names"]:
        raise ValueError("Feature mismatch between model meta and input data.")

    pred = model.predict(X)
    out = pd.DataFrame({"tx_id": df["tx_id"].to_numpy(), "predicted_TE": pred})
    if "species" in df.columns:
        out.insert(0, "species", df["species"].to_numpy())
    if "abundance" in df.columns:
        out["abundance"] = df["abundance"].to_numpy()
    if has_te and "TE" in df.columns:
        out["TE"] = df["TE"].to_numpy()
    out["predicted_TE_linear"] = np.power(2.0, pred)

    out_path = args.output or os.path.join(args.output_dir, "predictions.tsv")
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    out.to_csv(out_path, sep="\t", index=False)
    print(f"[predict] model={meta['model']} n={len(out)} -> {out_path}")


if __name__ == "__main__":
    main()
