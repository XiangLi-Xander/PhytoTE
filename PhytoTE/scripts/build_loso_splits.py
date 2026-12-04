"""Assign train/valid/test splits by *species* (leave-one-species-out).

PhytoTE's default splits are per gene and every species appears in all splits.
For the matrix task we want to know how well the model transfers to a species
it has never seen, so here a whole species is held out:

    test  = all rows of the held-out species
    valid = a random ``--val-frac`` share of the remaining conditions
    train = the rest

Training therefore uses the *other* organism labels only (e.g. for the default
task, 9 labels when one of the 10 is held out).

    python scripts/build_loso_splits.py --holdout bna \
        --out data/loso/species_bna.tsv --meta runs/loso/species_bna.json

``--holdout`` accepts several tags to hold out a group together (e.g. the two
rice labels ``--holdout osa osaind``).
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
    p.add_argument("--holdout", nargs="+", required=True,
                   help="species tag(s) held out as the test set")
    p.add_argument("--species-column", default="species")
    p.add_argument("--condition-column", default="pair_id")
    p.add_argument("--val-frac", type=float, default=0.05,
                   help="share of the remaining conditions used as validation")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", required=True)
    p.add_argument("--meta", default=None)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    df = pd.read_csv(args.data, sep="\t")
    sp_col = args.species_column
    holdout = set(args.holdout)
    present = set(df[sp_col].astype(str))
    missing = sorted(holdout - present)
    if missing:
        raise SystemExit(f"--holdout {missing} not in {sp_col}; have {sorted(present)}")

    is_test = df[sp_col].astype(str).isin(holdout)
    rest = df[~is_test]

    # Split the *conditions* of the remaining species into valid/train so that a
    # condition never spans the two.
    conds = np.array(sorted(rest[args.condition_column].astype(str).unique()))
    rng = np.random.RandomState(args.seed)
    rng.shuffle(conds)
    n_val = max(1, int(round(args.val_frac * len(conds))))
    valid_conds = set(conds[:n_val])

    col = df[args.condition_column].astype(str)
    df["split"] = np.where(is_test, "test",
                           np.where(col.isin(valid_conds), "valid", "train"))

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    df.to_csv(args.out, sep="\t", index=False)
    counts = df["split"].value_counts().to_dict()
    sp_counts = df[is_test][sp_col].value_counts().to_dict()
    print(f"[loso] holdout={sorted(holdout)}: rows={counts}; "
          f"test conditions={int(df[is_test][args.condition_column].nunique())}"
          f" ({len(valid_conds)} valid conditions)")

    if args.meta:
        os.makedirs(os.path.dirname(os.path.abspath(args.meta)), exist_ok=True)
        with open(args.meta, "w") as fh:
            json.dump({"holdout": sorted(holdout), "val_frac": args.val_frac,
                       "seed": args.seed, "test_species_counts": sp_counts,
                       "valid_conditions": sorted(valid_conds)}, fh, indent=2)


if __name__ == "__main__":
    main()
