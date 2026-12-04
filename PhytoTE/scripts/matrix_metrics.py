"""Overall and per-condition metrics between predicted and true TE matrices.

    python scripts/matrix_metrics.py --pred runs/te.tsv --truth data/te_truth.tsv \
        --out runs/te_metrics.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

PHYTO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PHYTO_ROOT not in sys.path:
    sys.path.insert(0, PHYTO_ROOT)
from src.metrics import regression_metrics  # noqa: E402


def load_matrix(path: str, fmt: str, **kw) -> pd.DataFrame:
    df = pd.read_csv(path, sep="\t")
    if fmt == "wide":
        return df.set_index(df.columns[0]).apply(pd.to_numeric, errors="coerce")
    gene_col = kw.get("gene_col") or df.columns[0]
    cond_col = kw.get("condition_col") or df.columns[1]
    val_col = kw.get("value_col") or df.columns[2]
    df[val_col] = pd.to_numeric(df[val_col], errors="coerce")
    return df.pivot_table(index=gene_col, columns=cond_col, values=val_col, aggfunc="first")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--pred", required=True)
    p.add_argument("--truth", required=True)
    p.add_argument("--format", choices=("wide", "long"), default="wide")
    p.add_argument("--out", default=None, help="JSON with overall + per-condition metrics")
    p.add_argument("--per-condition-out", default=None, help="CSV of per-condition metrics")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    pred = load_matrix(args.pred, args.format)
    truth = load_matrix(args.truth, args.format)
    genes = pred.index.intersection(truth.index)
    conds = pred.columns.intersection(truth.columns)
    pred = pred.loc[genes, conds]
    truth = truth.loc[genes, conds]

    p = pred.stack().to_numpy(dtype=float)
    t = truth.stack().to_numpy(dtype=float)
    mask = np.isfinite(p) & np.isfinite(t)
    overall = regression_metrics(t[mask], p[mask])
    overall["n_conditions"] = len(conds)
    overall["n_genes"] = len(genes)
    overall["n_cells"] = int(mask.sum())

    rows = []
    for c in conds:
        pc = pd.to_numeric(pred[c], errors="coerce").to_numpy(dtype=float)
        tc = pd.to_numeric(truth[c], errors="coerce").to_numpy(dtype=float)
        m = np.isfinite(pc) & np.isfinite(tc)
        if m.sum() < 3:
            continue
        met = regression_metrics(tc[m], pc[m])
        met["condition"] = c
        met["n"] = int(m.sum())
        rows.append(met)
    per_cond = pd.DataFrame(rows)

    print("[overall]", {k: round(v, 4) if isinstance(v, float) else v
                        for k, v in overall.items()})
    if not per_cond.empty:
        print("[per-condition] mean over conditions:",
              per_cond[["pearson", "spearman", "r2"]].mean().round(4).to_dict())

    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w") as fh:
            json.dump({"overall": overall,
                       "per_condition_mean": (per_cond[["pearson", "spearman", "r2"]]
                                              .mean().to_dict() if not per_cond.empty else {})},
                      fh, indent=2)
        print(f"[metrics] wrote {args.out}")
    if args.per_condition_out and not per_cond.empty:
        per_cond.to_csv(args.per_condition_out, sep="\t", index=False)


if __name__ == "__main__":
    main()
