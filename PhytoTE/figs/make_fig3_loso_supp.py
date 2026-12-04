"""Supplementary Fig 3 — cross-species transfer (LOSO), three representative species.

Draws held-out predicted-vs-measured log2(TE) hexbins for a chosen set of LOSO
folds (default: cre, tae, bna), plus a pooled metrics summary, into
``PhytoTE_paper/figures/fig3_mrnabert_te/sfig3_S3_cross_species_LOSO.tiff``.

    python figs/make_fig3_loso_supp.py
    python figs/make_fig3_loso_supp.py --tags cre tae bna
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG_PKG = os.environ.get("PHYTOTE_FIG_PKG", os.path.join(PROJECT_ROOT, "figures"))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "figs"))
sys.path.insert(0, FIG_PKG)

import make_fig3 as F3  # noqa: E402
FG = F3.FG
P = FG.P

DEFAULT_TAGS = ["cre", "tae", "bna"]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--loso-dir", default=os.path.join(PROJECT_ROOT, "runs", "loso"))
    p.add_argument("--out", default=os.path.join(FIG_PKG, "fig3_mrnabert_te"))
    p.add_argument("--tags", nargs="+", default=DEFAULT_TAGS)
    p.add_argument("--name", default="sfig3_S3_cross_species_LOSO")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    os.makedirs(args.out, exist_ok=True)
    frames, metrics = [], []
    for tag in args.tags:
        f = os.path.join(args.loso_dir, f"pred_{tag}.tsv")
        if not os.path.exists(f):
            print(f"[fig3-loso-supp] skip {tag}: {f} missing"); continue
        df = pd.read_csv(f, sep="\t")
        df["_tag"] = tag
        frames.append(df)
        metrics.append((tag, df, F3._metrics(df["TE"], df["pred"])))
    if not metrics:
        raise SystemExit("no LOSO folds found")

    allp = pd.concat(frames, ignore_index=True)
    pooled = F3._metrics(allp["TE"], allp["pred"])

    n = len(metrics)
    fig, axes = plt.subplots(1, n, figsize=(3.55 * n + 1.0, 3.8), squeeze=False)
    axes = axes.ravel()
    hb = None
    for ax, (tag, df, met) in zip(axes, metrics):
        hb = F3.hexscatter(ax, df["TE"], df["pred"])
        F3.metrics_box(ax, met, fontsize=F3.C_BOX_FS)
        ax.set_title(r"Held-out $\it{%s}$" % FG.SPECIES_LABEL.get(tag, tag).replace(" ", r"\ "))
        ax.set_xlabel("Predicted log$_2$(TE)")
        if ax is axes[0]:
            ax.set_ylabel("Measured log$_2$(TE)")
        else:
            ax.set_ylabel("")
        F3.clean(ax)
    fig.subplots_adjust(left=0.055, right=0.885, bottom=0.20, top=0.80, wspace=0.30)
    if hb is not None:
        cax = fig.add_axes([0.905, 0.22, 0.012, 0.55])
        cb = fig.colorbar(hb, cax=cax)
        cb.set_label("count (log)")
    fig.suptitle(
        "Cross-species transfer (leave-one-species-out) — pooled "
        f"ρ = {pooled['spearman']:.2f}",
        x=0.47, y=0.94, fontsize=FG.FONTSIZE)
    F3.save(fig, args.name, args.out, tight=False)
    print(f"[fig3-loso-supp] {args.name}.tiff  n={len(allp):,} "
          f"pooled rho={pooled['spearman']:.3f} r={pooled['pearson']:.3f} R2={pooled['r2']:.3f}")
    for tag, _, met in metrics:
        print(f"    {tag:6s} n={met['n']:>7,}  rho={met['spearman']:.3f}  "
              f"r={met['pearson']:.3f}  R2={met['r2']:.3f}")


if __name__ == "__main__":
    main()
