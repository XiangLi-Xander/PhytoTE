"""Leave-one-species-out (LOSO) cross-species evaluation of the ML models.

For each fold in PhytoTE's ``data/loso/te_loso_holdout_<species>.tsv`` the held
out species is the test set and the other species are train/valid. Results are
aggregated into ``<output_dir>/summary.json`` / ``summary.tsv``.

Example:
    python -m src.run_loso --loso_dir ../PhytoTE/data/loso --output_dir runs/loso
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import pandas as pd

from . import data as D
from . import models as M
from .train import set_seed, train_models

SPECIES = ["ath", "zma", "cre", "osa"]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="LOSO evaluation")
    p.add_argument("--loso_dir", default="../PhytoTE/data/loso")
    p.add_argument("--output_dir", default="runs/loso")
    p.add_argument("--cache_dir", default="runs/.feature_cache")
    p.add_argument("--models", nargs="+", default=M.DEFAULT_MODELS)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--n_jobs", type=int, default=-1)
    p.add_argument("--no_reference", action="store_true")
    p.add_argument("--species", nargs="+", default=SPECIES)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    collected: dict = {}
    for sp in args.species:
        path = os.path.join(args.loso_dir, f"te_loso_holdout_{sp}.tsv")
        print(f"\n===== LOSO holdout: {sp} ({path}) =====")
        df = D.load_table(path, for_training=True)
        # the fold files already carry a train/valid/test split column
        df["split"] = df["split"].str.lower().replace({"val": "valid"})
        base = D.build_base_features(df, cache_dir=args.cache_dir)
        X, names, info = D.build_design(df, base, use_reference=not args.no_reference)
        out_dir = os.path.join(args.output_dir, f"holdout_{sp}")
        res = train_models(
            df, X, names, args.models, seed=args.seed, n_jobs=args.n_jobs,
            output_dir=out_dir, info=info, verbose=True,
        )
        collected[sp] = res["results"]

    os.makedirs(args.output_dir, exist_ok=True)
    rows = []
    for name in args.models:
        entry = {"model": name}
        for metric in ("spearman", "pearson", "r2", "rmse"):
            vals = [collected[sp][name]["test"][metric] for sp in args.species]
            entry[f"{metric}_mean"] = float(np.mean(vals))
            for sp, v in zip(args.species, vals):
                entry[f"{metric}_{sp}"] = float(v)
        rows.append(entry)
    summary = pd.DataFrame(rows).sort_values("spearman_mean", ascending=False)
    summary.to_csv(os.path.join(args.output_dir, "summary.tsv"), sep="\t", index=False)
    with open(os.path.join(args.output_dir, "summary.json"), "w", encoding="utf-8") as fh:
        json.dump(collected, fh, indent=2)

    print("\n===== LOSO summary (test spearman by held-out species) =====")
    cols = ["model", "spearman_mean"] + [f"spearman_{sp}" for sp in args.species] + ["r2_mean"]
    print(summary[cols].to_string(index=False))
    print(f"\n[loso] artifacts in {args.output_dir}")


if __name__ == "__main__":
    main()
