#!/usr/bin/env python
"""Position-by-position Kozak mutagenesis.

The Kozak context is the last 6 nt of the 5'UTR (positions -6..-1) plus the
three bases immediately after the AUG (positions +4..+6).  The AUG itself
(+1..+3) is **never mutated**.

For every position we substitute the other three bases one at a time and score
the mutant:

    ΔTE = pred(mutant) - pred(reference)      # log2 TE

Only genes whose 5'UTR is <= 150 nt are used, because PhytoTE reads only the
first 150 nt of the 5'UTR; in longer 5'UTRs the Kozak context is outside the
sequence tower.

Usage
-----
    python scripts/kozak_scan.py --n-genes 100 --threads 20
    python scripts/kozak_scan.py --n-genes 5 --smoke
    python scripts/kozak_scan.py --summarize-only

Outputs
-------
    runs/kozak_scan_sample/
        kozak_mutations.tsv
        summary/position_summary.tsv
        summary/position_base_matrix.tsv
        summary/top_mutations.tsv
        figures/fig_kozak_scan_sample.png/pdf
        README.md
"""
from __future__ import annotations

import argparse
import os
import sys
from typing import List

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)

from seq_attribution import (  # noqa: E402
    BASES,
    CODON_AA,
    Scorer,
    clean,
    load_genes,
    split_codons,
)

KOZAK_POSITIONS = list(range(-6, 0)) + [4, 5, 6]


def codon_effect(ref_codon: str, alt_codon: str):
    aa_ref = CODON_AA.get(ref_codon, "?")
    aa_alt = CODON_AA.get(alt_codon, "?")
    if aa_ref == aa_alt:
        return aa_ref, aa_alt, "synonymous"
    if aa_alt == "*":
        return aa_ref, aa_alt, "stop_gained"
    if aa_ref == "*":
        return aa_ref, aa_alt, "stop_lost"
    return aa_ref, aa_alt, "nonsynonymous"


def build_rows(row, ref_idx: int, pair_id: str) -> List[dict]:
    u5, cds = clean(row.utr5_sequence), clean(row.cds_sequence)
    codons = split_codons(cds)
    if len(u5) < 6 or len(codons) < 2:
        return []
    kozak = u5[-6:]
    aug = codons[0]
    post = codons[1]
    rows: List[dict] = []

    def add(position: int, region: str, ref_base: str, alt_base: str,
            new_u5: str, new_cds: str, effect: str,
            aa_ref: str = "", aa_alt: str = "", codon_pos: int = -1) -> None:
        rows.append({
            "tx_id": f"{row.gene}::kozak::{position}::{alt_base}",
            "gene": row.gene,
            "position": int(position),
            "region": region,
            "ref_base": ref_base,
            "alt_base": alt_base,
            "kozak_ref": kozak,
            "aug": aug,
            "post_codon": post,
            "effect": effect,
            "aa_ref": aa_ref,
            "aa_alt": aa_alt,
            "codon_pos": codon_pos,
            "utr5_sequence": new_u5,
            "cds_sequence": new_cds,
            "utr3_sequence": clean(row.utr3_sequence),
            "abundance": float(row.abundance),
            "pair_id": pair_id,
            "ref_idx": ref_idx,
        })

    # -6..-1: last six bases of the 5'UTR
    for offset, pos in enumerate(range(-6, 0)):
        i = len(u5) - 6 + offset
        ref = u5[i]
        if ref not in BASES:
            continue
        for alt in BASES:
            if alt == ref:
                continue
            new_u5 = u5[:i] + alt + u5[i + 1:]
            add(pos, "5utr", ref, alt, new_u5, cds, "5utr")

    # +4..+6: positions 3..5 of the CDS (second codon); AUG untouched
    ref_codon = post
    for k in range(3):
        pos = 4 + k
        i = 3 + k
        ref = cds[i]
        if ref not in BASES:
            continue
        for alt in BASES:
            if alt == ref:
                continue
            alt_codon = ref_codon[:k] + alt + ref_codon[k + 1:]
            aa_ref, aa_alt, effect = codon_effect(ref_codon, alt_codon)
            new_cds = cds[:i] + alt + cds[i + 1:]
            add(pos, "cds", ref, alt, u5, new_cds, effect,
                aa_ref, aa_alt, k)

    return rows


def summarize(mut: pd.DataFrame, out_dir: str) -> pd.DataFrame:
    summary_dir = os.path.join(out_dir, "summary")
    os.makedirs(summary_dir, exist_ok=True)
    mut = mut.copy()
    mut["abs_delta_te"] = mut["delta_te"].abs()

    position = (mut.groupby(["position", "region"])
                .agg(n=("delta_te", "count"),
                     n_genes=("gene", "nunique"),
                     mean_delta=("delta_te", "mean"),
                     median_delta=("delta_te", "median"),
                     mean_abs=("abs_delta_te", "mean"),
                     median_abs=("abs_delta_te", "median"),
                     sd=("delta_te", "std"))
                .reset_index())
    position["rank"] = position["mean_abs"].rank(ascending=False, method="min").astype(int)
    position = position.sort_values("rank")
    position.to_csv(os.path.join(summary_dir, "position_summary.tsv"),
                    sep="\t", index=False)

    matrix = (mut.pivot_table(index="position", columns="alt_base",
                              values="delta_te", aggfunc="mean")
              .reindex(KOZAK_POSITIONS))
    matrix.to_csv(os.path.join(summary_dir, "position_base_matrix.tsv"), sep="\t")

    top = mut.sort_values("abs_delta_te", ascending=False).head(300)
    top.to_csv(os.path.join(summary_dir, "top_mutations.tsv"),
               sep="\t", index=False)
    return position


def plot_sample(mut: pd.DataFrame, position: pd.DataFrame, out_dir: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig_dir = os.path.join(out_dir, "figures")
    os.makedirs(fig_dir, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    ax = axes.ravel()

    # A. mean |dTE| by position
    pos = position.set_index("position").reindex(KOZAK_POSITIONS).dropna(subset=["mean_abs"])
    xt = np.arange(len(pos))
    ax[0].bar(xt, pos["mean_abs"], color="#4C72B0")
    ax[0].set_xticks(xt)
    ax[0].set_xticklabels([str(p) for p in pos.index])
    # AUG sits between -1 and +4
    ax[0].axvspan(5.5, 6.5, color="0.9", zorder=0)
    ax[0].text(6.0, ax[0].get_ylim()[1] * 0.9, "AUG\nprotected", ha="center",
               fontsize=7, color="0.4")
    ax[0].set_xlabel("position relative to AUG")
    ax[0].set_ylabel("mean |ΔTE|")
    ax[0].set_title("A  Kozak position sensitivity")

    # B. position x base heatmap (signed)
    mat = mut.pivot_table(index="position", columns="alt_base",
                          values="delta_te", aggfunc="mean").reindex(KOZAK_POSITIONS)
    mat = mat.reindex(columns=list(BASES))
    im = ax[1].imshow(mat.values, cmap="RdBu_r", aspect="auto",
                      vmin=-np.nanmax(np.abs(mat.values)), vmax=np.nanmax(np.abs(mat.values)))
    ax[1].set_xticks(np.arange(4)); ax[1].set_xticklabels(list(BASES))
    ax[1].set_yticks(np.arange(len(KOZAK_POSITIONS)))
    ax[1].set_yticklabels([str(p) for p in KOZAK_POSITIONS])
    ax[1].set_xlabel("substituted base")
    ax[1].set_ylabel("position")
    ax[1].set_title("B  Signed ΔTE: position × base")
    plt.colorbar(im, ax=ax[1], label="mean ΔTE")

    # C. distributions
    groups, labels = [], []
    for p in KOZAK_POSITIONS:
        sub = mut[mut["position"] == p]
        if sub.empty:
            continue
        groups.append(sub["delta_te"].values)
        labels.append(str(p))
    ax[2].boxplot(groups, labels=labels, showfliers=False)
    ax[2].axhline(0, color="0.5", lw=0.8)
    ax[2].axvspan(6.5, 7.5, color="0.9", zorder=0)
    ax[2].set_xlabel("position relative to AUG")
    ax[2].set_ylabel("ΔTE (log2)")
    ax[2].set_title("C  Signed ΔTE distribution")

    # D. effect by substitution base
    base_summary = (mut.groupby("alt_base")["delta_te"]
                    .agg(mean="mean", sem=lambda x: np.std(x) / max(1, np.sqrt(len(x))))
                    .reindex(list(BASES)).dropna())
    ax[3].bar(base_summary.index, base_summary["mean"], yerr=base_summary["sem"],
              color="#DD8452")
    ax[3].axhline(0, color="0.5", lw=0.8)
    ax[3].set_xlabel("substituted base")
    ax[3].set_ylabel("mean ΔTE")
    ax[3].set_title("D  Effect by base")

    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(fig_dir, f"fig_kozak_scan_sample.{ext}"),
                    dpi=300, bbox_inches="tight")
    plt.close(fig)


README = """# Kozak position-by-position mutagenesis

## Definition

Kozak context used here:

```text
5'UTR last 6 nt          AUG        +4..+6
   -6 -5 -4 -3 -2 -1   +1 +2 +3   +4 +5 +6
```

* `-6..-1` are mutated as 5'UTR bases.
* `+4..+6` are the second codon; mutations are annotated as
  synonymous / nonsynonymous / stop.
* **AUG (+1..+3) is never mutated.**

For each position, the other three bases are substituted one at a time and
`ΔTE = pred(mutant) - pred(reference)` is recorded.

## Why only short 5'UTRs

PhytoTE reads only the **first 150 nt** of the 5'UTR.  If the 5'UTR is longer,
the Kozak context (last 6 nt) is outside the sequence tower.  The scan therefore
keeps genes with `len(5'UTR) <= 150` (and `>= 6`).

## Data

- *Arabidopsis thaliana*, condition `GSE104028|col0aseq`, test split
- `--n-genes` short-5'UTR genes (default 100)
- Fixed abundance and marker vector; context frozen to the reference values

## Outputs

```text
runs/kozak_scan_sample/
├── kozak_mutations.tsv
├── summary/position_summary.tsv
├── summary/position_base_matrix.tsv
├── summary/top_mutations.tsv
├── figures/fig_kozak_scan_sample.png/pdf
└── README.md
```

`position_summary.tsv` ranks positions by mean |ΔTE|; `position_base_matrix.tsv`
contains the signed effect for each position × substituted base.

## Caveats

- In-silico prediction; TE is not measured.
- A mutation may create or destroy an upstream AUG/uORF, so the effect is not
  purely "Kozak strength".
- +4..+6 changes the second amino acid unless the substitution is synonymous.
- This is a sample; scale up after inspecting the figure.
"""


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", default=os.path.join(ROOT, "runs", "kozak_scan_sample"))
    ap.add_argument("--data", default=os.path.join(ROOT, "data", "te_combined_pair_k3.tsv"))
    ap.add_argument("--run-dir", default=os.path.join(ROOT, "runs", "final_main_markers"))
    ap.add_argument("--pair-id", default="GSE104028|col0aseq")
    ap.add_argument("--gene-list", default=None,
                    help="shared gene table; overrides the short-5'UTR pool")
    ap.add_argument("--n-genes", type=int, default=100)
    ap.add_argument("--max-utr5", type=int, default=150)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--threads", type=int, default=20)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--summarize-only", action="store_true")
    args = ap.parse_args()
    if args.smoke:
        args.n_genes = min(args.n_genes, 10)
        args.batch_size = min(args.batch_size, 8)
        args.threads = min(args.threads, 8)

    os.makedirs(args.out_dir, exist_ok=True)
    if args.summarize_only:
        mut = pd.read_csv(os.path.join(args.out_dir, "kozak_mutations.tsv"), sep="\t")
        position = summarize(mut, args.out_dir)
        plot_sample(mut, position, args.out_dir)
        with open(os.path.join(args.out_dir, "README.md"), "w", encoding="utf-8") as fh:
            fh.write(README)
        print(f"[kozak] summaries rebuilt -> {args.out_dir}")
        return

    # Use the shared gene list when provided; otherwise build a short-5'UTR pool.
    if args.gene_list:
        genes = load_genes(args.data, args.pair_id, args.n_genes, args.seed,
                           gene_list=args.gene_list)
        genes = genes[genes["utr5_sequence"].str.len().between(6, args.max_utr5)]
        genes = genes.head(args.n_genes).reset_index(drop=True)
        print(f"[kozak] shared list: using {len(genes)} genes")
    else:
        pool = load_genes(args.data, args.pair_id, max(800, args.n_genes * 4), args.seed)
        pool = pool[pool["utr5_sequence"].str.len().between(6, args.max_utr5)]
        genes = pool.head(args.n_genes).reset_index(drop=True)
        print(f"[kozak] short-5'UTR genes available: {len(pool)}; using {len(genes)}")

    scorer = Scorer(args.run_dir, device=args.device, batch_size=args.batch_size,
                    threads=args.threads)
    ref_df = pd.DataFrame({
        "tx_id": ["ref::" + g for g in genes["gene"]],
        "utr5_sequence": genes["utr5_sequence"],
        "cds_sequence": genes["cds_sequence"],
        "utr3_sequence": genes["utr3_sequence"],
        "abundance": genes["abundance"].astype(float),
        "pair_id": args.pair_id,
    })
    ref_te = scorer.predict(ref_df)
    ref_ctx = scorer.dataset(ref_df).context

    rows: List[dict] = []
    for i, row in genes.iterrows():
        rows.extend(build_rows(row, i, args.pair_id))
    mut = pd.DataFrame(rows)
    print(f"[kozak] {len(genes)} genes -> {len(mut)} mutations")

    pred = scorer.predict(mut, freeze_context=True,
                          ref_context=ref_ctx[mut["ref_idx"].to_numpy()])
    mut["te_ref"] = ref_te[mut["ref_idx"].to_numpy()]
    mut["predicted_TE"] = pred
    mut["delta_te"] = mut["predicted_TE"] - mut["te_ref"]
    mut = mut.drop(columns=["utr5_sequence", "cds_sequence", "utr3_sequence"])
    mut.to_csv(os.path.join(args.out_dir, "kozak_mutations.tsv"),
               sep="\t", index=False)

    position = summarize(mut, args.out_dir)
    plot_sample(mut, position, args.out_dir)
    with open(os.path.join(args.out_dir, "README.md"), "w", encoding="utf-8") as fh:
        fh.write(README)
    print(f"[kozak] outputs -> {args.out_dir}")


if __name__ == "__main__":
    main()
