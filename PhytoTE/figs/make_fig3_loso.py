"""Add a LOSO scatter panel to Fig 3.

Reads the per-cell predictions written by ``scripts/eval_loso.py``
(``runs/loso/pred_<tag>.tsv``) and draws a predicted-vs-measured log2(TE)
hexbin scatter for each held-out species, using the same style as the other
Fig-3 scatter panels, into ``PhytoTE_paper/figures/fig3_mrnabert_te/``.

    python figs/make_fig3_loso.py                 # all LOSO folds present
    python figs/make_fig3_loso.py --tag osa+osaind
"""
from __future__ import annotations

import argparse
import glob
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

import make_fig3 as F3  # noqa: E402  (reuse hexscatter / metrics_box / save / style)
FG = F3.FG
P = FG.P

NICE = {"osa+osaind": "O. sativa (rice)", "osa": "O. sativa japonica",
        "osaind": "O. sativa indica"}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--loso-dir", default=os.path.join(PROJECT_ROOT, "runs", "loso"))
    p.add_argument("--out", default=os.path.join(FIG_PKG, "fig3_mrnabert_te"))
    p.add_argument("--tag", default=None, help="only this fold tag (e.g. osa+osaind)")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    os.makedirs(args.out, exist_ok=True)
    files = sorted(glob.glob(os.path.join(args.loso_dir, "pred_*.tsv")))
    if args.tag:
        files = [f for f in files if os.path.basename(f) == f"pred_{args.tag}.tsv"]
    if not files:
        raise SystemExit(f"no LOSO predictions in {args.loso_dir} (pred_<tag>.tsv)")

    for f in files:
        tag = os.path.basename(f)[len("pred_"):-len(".tsv")]
        df = pd.read_csv(f, sep="\t")
        y, p = df["TE"].to_numpy(float), df["pred"].to_numpy(float)
        fig, ax = plt.subplots(figsize=F3.SCATTER_FS)
        hb = F3.hexscatter(ax, y, p)
        F3.metrics_box(ax, F3._metrics(y, p), fontsize=F3.C_BOX_FS)
        latin = NICE.get(tag) or FG.SPECIES_LABEL.get(tag, tag)
        ax.set_title(r"Held-out $\it{%s}$" % latin.replace(" ", r"\ "))
        ax.set_xlabel("Predicted log$_2$(TE)")
        ax.set_ylabel("Measured log$_2$(TE)")
        fig.colorbar(hb, ax=ax, fraction=0.046, pad=0.03).set_label("count (log)")
        F3.clean(ax)
        fig.tight_layout()
        safe = tag.replace("+", "_")
        name = f"fig3_C3_scatter_LOSO_{safe}_hexbin"
        F3.save(fig, name, args.out, tight=False)
        plt.close(fig)
        print(f"[fig3-loso] {name}.tiff  (n={len(df):,}, "
              f"rho={F3._metrics(y, p)['spearman']:.3f}, r={F3._metrics(y, p)['pearson']:.3f})")


if __name__ == "__main__":
    main()
