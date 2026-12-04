"""Assign train/valid/test splits by *condition* (leave-condition-out).

PhytoTE's default splits are per gene (a gene never spans splits) but every
condition appears in all splits.  For the matrix task we care about conditions
the model has never seen, so here whole conditions are held out:

    test  = conditions of fold k          (zero-shot conditions)
    valid = conditions of fold (k+1) % n
    train = all remaining conditions

The output is a copy of the PhytoTE table with the ``split`` column rewritten,
plus a JSON listing the held-out conditions.

    python scripts/build_loco_splits.py --fold 0 --n-folds 5 \
        --out data/loco/fold0.tsv --meta out/loco/fold0.json
"""
from __future__ import annotations

import argparse
import json
import os
from typing import List

import numpy as np
import pandas as pd

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_DATA = os.path.join(PROJECT_ROOT, "data", "te_combined_pair_k3.tsv")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", default=DEFAULT_DATA)
    p.add_argument("--condition-column", default="pair_id")
    p.add_argument("--n-folds", type=int, default=5)
    p.add_argument("--fold", type=int, required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", required=True)
    p.add_argument("--meta", default=None, help="JSON with held-out condition lists")
    return p.parse_args()


def fold_conditions(conditions: List[str], n_folds: int, seed: int) -> List[List[str]]:
    conds = np.array(sorted(set(conditions)))
    rng = np.random.RandomState(seed)
    rng.shuffle(conds)
    return [list(c) for c in np.array_split(conds, n_folds)]


def main() -> None:
    args = parse_args()
    df = pd.read_csv(args.data, sep="\t")
    folds = fold_conditions(df[args.condition_column].astype(str).tolist(),
                            args.n_folds, args.seed)
    if not 0 <= args.fold < args.n_folds:
        raise SystemExit(f"--fold must be in [0, {args.n_folds - 1}]")
    test_conds = set(folds[args.fold])
    valid_conds = set(folds[(args.fold + 1) % args.n_folds])

    col = df[args.condition_column].astype(str)
    df["split"] = np.where(col.isin(test_conds), "test",
                           np.where(col.isin(valid_conds), "valid", "train"))

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    df.to_csv(args.out, sep="\t", index=False)
    counts = df["split"].value_counts().to_dict()
    print(f"[loco] fold {args.fold}/{args.n_folds}: rows={counts} "
          f"({len(test_conds)} test conditions, {len(valid_conds)} valid)")

    if args.meta:
        os.makedirs(os.path.dirname(os.path.abspath(args.meta)), exist_ok=True)
        with open(args.meta, "w") as fh:
            json.dump({"fold": args.fold, "n_folds": args.n_folds,
                       "test_conditions": sorted(test_conds),
                       "valid_conditions": sorted(valid_conds)}, fh, indent=2)


if __name__ == "__main__":
    main()
