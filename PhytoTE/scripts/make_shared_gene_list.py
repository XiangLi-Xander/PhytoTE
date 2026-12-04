#!/usr/bin/env python
"""Build the shared gene list used by all four Fig. 4 analyses.

Every Fig. 4 workflow (codon deletion, region partition, motif scan, Kozak)
must use the same genes.  Kozak is only modelled when the 5'UTR is <=150 nt,
so the shared pool is restricted to 5'UTR length 6-150 nt.  Within that pool we
sample proportional to TE decile x CDS-length quartile strata.

Outputs
-------
    runs/analysis_genes_500.tsv   # main 500-gene set
    runs/analysis_genes_50.tsv    # 50-gene subset for quick validation
"""
from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def stratified_sample(pool: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    if n >= len(pool):
        return pool.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    work = pool.copy()
    work["te_bin"] = pd.qcut(work["TE"].rank(method="first"), 10, labels=False)
    work["cds_bin"] = pd.qcut(work["cds_sequence"].str.len().rank(method="first"),
                              4, labels=False)
    frac = n / len(work)
    parts = []
    for (a, b), group in work.groupby(["te_bin", "cds_bin"]):
        k = max(1, int(round(len(group) * frac)))
        k = min(k, len(group))
        parts.append(group.sample(n=k, random_state=seed + int(a) * 10 + int(b)))
    out = pd.concat(parts).drop_duplicates("tx_id")
    if len(out) < n:
        rest = work[~work["tx_id"].isin(out["tx_id"])]
        out = pd.concat([out, rest.sample(n=min(n - len(out), len(rest)),
                                          random_state=seed + 7)])
    return out.sample(frac=1.0, random_state=seed).head(n).reset_index(drop=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", default=os.path.join(ROOT, "data", "te_combined_pair_k3.tsv"))
    ap.add_argument("--pair-id", default="GSE104028|col0aseq")
    ap.add_argument("--n-main", type=int, default=500)
    ap.add_argument("--n-sample", type=int, default=50)
    ap.add_argument("--max-utr5", type=int, default=150)
    ap.add_argument("--min-utr5", type=int, default=6)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-dir", default=os.path.join(ROOT, "runs"))
    args = ap.parse_args()

    cols = ["species", "tx_id", "pair_id", "utr5_sequence", "cds_sequence",
            "utr3_sequence", "abundance", "TE", "split"]
    df = pd.read_csv(args.data, sep="\t", usecols=cols)
    df = df[(df["species"] == "ath") & (df["split"] == "test") &
            (df["pair_id"] == args.pair_id)].drop_duplicates("tx_id").reset_index(drop=True)
    lengths = df["utr5_sequence"].str.len()
    pool = df[lengths.between(args.min_utr5, args.max_utr5)].copy().reset_index(drop=True)
    print(f"[genes] condition={args.pair_id}: {len(df)} genes; "
          f"shared pool (5'UTR {args.min_utr5}-{args.max_utr5}) = {len(pool)}")

    main = stratified_sample(pool, args.n_main, args.seed)
    main["gene"] = main["tx_id"].astype(str)
    keep = ["gene", "tx_id", "species", "pair_id", "utr5_sequence", "cds_sequence",
            "utr3_sequence", "abundance", "TE", "split"]
    main = main[keep]
    os.makedirs(args.out_dir, exist_ok=True)
    main_path = os.path.join(args.out_dir, f"analysis_genes_{args.n_main}.tsv")
    main.to_csv(main_path, sep="\t", index=False)

    sub = main.sample(n=min(args.n_sample, len(main)), random_state=args.seed)
    sub = sub.sort_values("TE").reset_index(drop=True)
    sub_path = os.path.join(args.out_dir, f"analysis_genes_{args.n_sample}.tsv")
    sub.to_csv(sub_path, sep="\t", index=False)

    print(f"[genes] wrote {main_path} ({len(main)}) and {sub_path} ({len(sub)})")
    print("[genes] 5'UTR length:", main["utr5_sequence"].str.len().describe().round(1).to_dict())
    print("[genes] TE:", main["TE"].describe().round(2).to_dict())


if __name__ == "__main__":
    main()
