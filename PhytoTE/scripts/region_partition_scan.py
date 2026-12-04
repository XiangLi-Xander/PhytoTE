#!/usr/bin/env python
"""Fine-grained region shuffling: front / middle / back of each mRNA region.

The earlier region scan used coarse windows (5'UTR distal/proximal, CDS
start/end, 3'UTR start/end).  Here each region is split into three equal parts
and each part is shuffled independently:

    5'UTR   : front | middle | back
    CDS     : front | middle | back
    3'UTR   : front | middle | back

Start and stop codons are protected:

* CDS front excludes codon 0 (ATG)
* 3'UTR front excludes positions 0-2 (the stop codon)
* CDS shuffling is codon-based, so the reading frame is preserved

Only the modelled part of each region can affect the sequence tower:
5'UTR first 150 nt, CDS first 220 + last 60 codons, 3'UTR first 40 + last 40 nt.
``n_shuffled`` records how many nucleotides/codons actually changed; parts with
``n_shuffled == 0`` are skipped.

Usage
-----
    python scripts/region_partition_scan.py --n-genes 200 --threads 20
    python scripts/region_partition_scan.py --n-genes 5 --smoke
    python scripts/region_partition_scan.py --summarize-only

Outputs
-------
    runs/region_partition_sample/
        region_partition_raw.tsv
        summary/partition_summary.tsv
        summary/partition_by_gene.tsv
        figures/fig_region_partition_sample.png/pdf
        README.md
"""
from __future__ import annotations

import argparse
import os
import random
import sys
from typing import List, Sequence, Tuple

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)

from seq_attribution import (  # noqa: E402
    STOP_CODONS,
    Scorer,
    clean,
    load_genes,
    modeled_codon_indices,
    modeled_utr_ranges,
    split_codons,
    utr_block,
)

PARTS = ("front", "middle", "back")


def thirds(length: int) -> List[Tuple[str, int, int]]:
    if length < 3:
        return []
    b1, b2 = length // 3, (2 * length) // 3
    return [("front", 0, b1), ("middle", b1, b2), ("back", b2, length)]


def merge_ranges(ranges: Sequence[Tuple[int, int]]) -> List[Tuple[int, int]]:
    out: List[Tuple[int, int]] = []
    for a, b in sorted(ranges):
        if b <= a:
            continue
        if out and a <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], b))
        else:
            out.append((a, b))
    return out


def shuffle_nucleotide_ranges(seq: str, ranges: Sequence[Tuple[int, int]],
                              rng: random.Random) -> Tuple[str, int]:
    chars = list(seq)
    n = 0
    for a, b in merge_ranges(ranges):
        a, b = max(0, a), min(len(chars), b)
        if b <= a:
            continue
        sub = chars[a:b]
        rng.shuffle(sub)
        chars[a:b] = sub
        n += b - a
    return "".join(chars), n


def shuffle_codon_ranges(codons: List[str], ranges: Sequence[Tuple[int, int]],
                         rng: random.Random,
                         protect: Sequence[int] = ()) -> Tuple[List[str], int]:
    out = list(codons)
    protect = set(protect)
    n = 0
    for a, b in merge_ranges(ranges):
        idx = [j for j in range(max(0, a), min(len(out), b)) if j not in protect]
        if not idx:
            continue
        vals = [out[j] for j in idx]
        rng.shuffle(vals)
        for j, v in zip(idx, vals):
            out[j] = v
        n += len(idx)
    return out, n


def build_rows(row, budget, ref_idx: int, pair_id: str, reps: int,
               seed: int) -> List[dict]:
    u5, cds, u3 = clean(row.utr5_sequence), clean(row.cds_sequence), clean(row.utr3_sequence)
    codons = split_codons(cds)
    n_cod = len(codons)
    modelled_codons = set(modeled_codon_indices(n_cod, budget))
    rows: List[dict] = []

    def emit(region: str, part: str, region_len: int, n_shuffled: int,
             u5m: str, cdsm: str, u3m: str, rep: int) -> None:
        if n_shuffled <= 0:
            return
        rows.append({
            "tx_id": f"{row.gene}::{region}::{part}::{rep}",
            "gene": row.gene,
            "region": region,
            "part": part,
            "rep": rep,
            "region_len": int(region_len),
            "n_shuffled": int(n_shuffled),
            "utr5_sequence": u5m,
            "cds_sequence": cdsm,
            "utr3_sequence": u3m,
            "abundance": float(row.abundance),
            "pair_id": pair_id,
            "ref_idx": ref_idx,
        })

    # 5'UTR: model sees the first 150 nt
    L5 = len(u5)
    modeled5 = min(L5, int(budget.utr5))
    for pi, (part, a, b) in enumerate(thirds(L5)):
        ranges = [(a, min(b, modeled5))]
        for rep in range(reps):
            rng = random.Random(seed + 131 * ref_idx + 17 * rep + pi)
            u5m, n = shuffle_nucleotide_ranges(u5, ranges, rng)
            emit("5utr", part, L5, n, u5m, cds, u3, rep)

    # CDS: codon-based; protect start codon (index 0) and any internal stop
    for pi, (part, a, b) in enumerate(thirds(n_cod)):
        ranges = [(a, b)]
        stop_idx = [j for j in range(a, b) if codons[j] in STOP_CODONS]
        protect = tuple(sorted({0, *stop_idx}))
        for rep in range(reps):
            rng = random.Random(seed + 257 * ref_idx + 19 * rep + pi)
            new, n = shuffle_codon_ranges(codons, ranges, rng, protect=protect)
            emit("cds", part, n_cod * 3, n * 3, u5, "".join(new), u3, rep)

    # 3'UTR: model sees first 40 + last 40 nt; protect the stop codon (0-2)
    L3 = len(u3)
    modeled3 = modeled_utr_ranges(L3, int(budget.utr3_start), int(budget.utr3_end),
                                  block=utr_block(budget, "utr3"))
    for pi, (part, a, b) in enumerate(thirds(L3)):
        ranges = []
        for ma, mb in modeled3:
            lo, hi = max(a, ma), min(b, mb)
            lo = max(lo, 3)  # stop codon
            if hi > lo:
                ranges.append((lo, hi))
        for rep in range(reps):
            rng = random.Random(seed + 379 * ref_idx + 23 * rep + pi)
            u3m, n = shuffle_nucleotide_ranges(u3, ranges, rng)
            emit("3utr", part, L3, n, u5, cds, u3m, rep)

    return rows


def summarize(raw: pd.DataFrame, out_dir: str) -> pd.DataFrame:
    summary_dir = os.path.join(out_dir, "summary")
    os.makedirs(summary_dir, exist_ok=True)
    raw = raw.copy()
    raw["abs_delta_te"] = raw["delta_te"].abs()
    summary = (raw.groupby(["region", "part"])
               .agg(n=("delta_te", "count"),
                    n_genes=("gene", "nunique"),
                    mean_delta=("delta_te", "mean"),
                    median_delta=("delta_te", "median"),
                    sd_delta=("delta_te", "std"),
                    mean_abs=("abs_delta_te", "mean"),
                    median_abs=("abs_delta_te", "median"),
                    mean_n_shuffled=("n_shuffled", "mean"),
                    median_n_shuffled=("n_shuffled", "median"))
               .reset_index())
    summary["part"] = pd.Categorical(summary["part"], PARTS, ordered=True)
    summary = summary.sort_values(["region", "part"]).reset_index(drop=True)
    summary.to_csv(os.path.join(summary_dir, "partition_summary.tsv"),
                   sep="\t", index=False)

    per_gene = (raw.assign(abs_delta_te=raw["delta_te"].abs())
                .groupby(["gene", "region", "part"])
                .agg(mean_abs=("abs_delta_te", "mean"),
                     n=("delta_te", "size"),
                     n_shuffled=("n_shuffled", "mean"))
                .reset_index())
    per_gene.to_csv(os.path.join(summary_dir, "partition_by_gene.tsv"),
                    sep="\t", index=False)
    return summary


def plot_sample(raw: pd.DataFrame, summary: pd.DataFrame, out_dir: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig_dir = os.path.join(out_dir, "figures")
    os.makedirs(fig_dir, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    ax = axes.ravel()

    order_regions = [r for r in ("5utr", "cds", "3utr") if r in set(summary["region"])]
    colors = {"front": "#4C72B0", "middle": "#DD8452", "back": "#55A868"}
    width = 0.25
    for i, part in enumerate(PARTS):
        sub = summary[summary["part"] == part].set_index("region").reindex(order_regions)
        x = np.arange(len(order_regions)) + (i - 1) * width
        ax[0].bar(x, sub["mean_abs"], width=width, label=part,
                  color=colors[part])
    ax[0].set_xticks(np.arange(len(order_regions)))
    ax[0].set_xticklabels(order_regions)
    ax[0].set_ylabel("mean |ΔTE|")
    ax[0].set_title("A  Front / middle / back")
    ax[0].legend(frameon=False)

    # B. signed distributions
    labels, groups = [], []
    for region in order_regions:
        for part in PARTS:
            sub = raw[(raw["region"] == region) & (raw["part"] == part)]
            if sub.empty:
                continue
            labels.append(f"{region}\n{part}")
            groups.append(sub["delta_te"].values)
    ax[1].boxplot(groups, labels=labels, showfliers=False)
    ax[1].axhline(0, color="0.5", lw=0.8)
    ax[1].tick_params(axis="x", rotation=90, labelsize=7)
    ax[1].set_ylabel("ΔTE (log2)")
    ax[1].set_title("B  Signed ΔTE")

    # C. effect vs number of shuffled nucleotides/codons
    for region in order_regions:
        sub = raw[raw["region"] == region]
        ax[2].scatter(sub["n_shuffled"], sub["delta_te"].abs(), s=8, alpha=0.35,
                      label=region)
    ax[2].set_xscale("log")
    ax[2].set_xlabel("n shuffled (nt; CDS shown as nt)")
    ax[2].set_ylabel("|ΔTE|")
    ax[2].set_title("C  Effect vs. shuffled length")
    ax[2].legend(frameon=False, fontsize=8)

    # D. heatmap
    mat = np.full((len(order_regions), len(PARTS)), np.nan)
    for i, region in enumerate(order_regions):
        for j, part in enumerate(PARTS):
            sub = summary[(summary["region"] == region) & (summary["part"] == part)]
            if not sub.empty:
                mat[i, j] = sub["mean_abs"].iloc[0]
    im = ax[3].imshow(mat, cmap="viridis", aspect="auto")
    ax[3].set_xticks(np.arange(len(PARTS)))
    ax[3].set_xticklabels(PARTS)
    ax[3].set_yticks(np.arange(len(order_regions)))
    ax[3].set_yticklabels(order_regions)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            if np.isfinite(mat[i, j]):
                ax[3].text(j, i, f"{mat[i, j]:.3f}", ha="center", va="center",
                           color="w" if mat[i, j] < np.nanmax(mat) * 0.6 else "k")
    ax[3].set_title("D  Mean |ΔTE| matrix")
    plt.colorbar(im, ax=ax[3], label="mean |ΔTE|")

    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(fig_dir, f"fig_region_partition_sample.{ext}"),
                    dpi=300, bbox_inches="tight")
    plt.close(fig)


README = """# Region partition scan: front / middle / back

## Method

Each mRNA region is split into three equal parts and each part is shuffled
independently, then the mutant is scored against the reference:

```text
ΔTE = pred(mutant) - pred(reference)      # log2 TE
```

| region | partition | shuffle unit |
|---|---|---|
| 5'UTR | front / middle / back | nucleotides |
| CDS | front / middle / back | codons (frame preserved) |
| 3'UTR | front / middle / back | nucleotides |

Three independent shuffles are done per gene × region × part.

## Protection of start and stop codons

- **CDS front**: codon 0 (`ATG`) is never shuffled.
- **3'UTR front**: positions 0-2 (the stop codon) are never shuffled.
- CDS shuffling is codon-based, so the reading frame is preserved.
- Any stop codon present inside the CDS is also protected.

## Modelled windows

The model only sees:

- 5'UTR: first 150 nt
- CDS: first 220 + last 60 codons
- 3'UTR: first 40 + last 40 nt

`n_shuffled` records how many nucleotides/codons actually changed.  Parts with
`n_shuffled == 0` are skipped.  For long genes, the middle third of the CDS or
3'UTR may be largely unmodelled; this is a property of the model, not a
biological result.

## Data

- *Arabidopsis thaliana*, condition `GSE104028|col0aseq`, test split
- `--n-genes` TE-stratified genes (default 200)
- Fixed abundance and marker vector; context frozen to the reference values

## Outputs

```text
runs/region_partition_sample/
├── region_partition_raw.tsv
├── summary/partition_summary.tsv
├── summary/partition_by_gene.tsv
├── figures/fig_region_partition_sample.png/pdf
└── README.md
```

## Caveats

- In-silico prediction; TE is not measured.
- Shuffling changes sequence order while preserving composition; it is a strong
  out-of-distribution perturbation.
- Parts with no modelled bases cannot affect the sequence tower and are skipped.
"""


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", default=os.path.join(ROOT, "runs", "region_partition_sample"))
    ap.add_argument("--data", default=os.path.join(ROOT, "data", "te_combined_pair_k3.tsv"))
    ap.add_argument("--run-dir", default=os.path.join(ROOT, "runs", "final_main_markers"))
    ap.add_argument("--pair-id", default="GSE104028|col0aseq")
    ap.add_argument("--gene-list", default=None,
                    help="shared gene table; overrides --n-genes")
    ap.add_argument("--n-genes", type=int, default=200)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--threads", type=int, default=20)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--summarize-only", action="store_true")
    args = ap.parse_args()
    if args.smoke:
        args.n_genes = min(args.n_genes, 5)
        args.reps = min(args.reps, 2)
        args.batch_size = min(args.batch_size, 8)
        args.threads = min(args.threads, 8)

    os.makedirs(args.out_dir, exist_ok=True)
    if args.summarize_only:
        raw = pd.read_csv(os.path.join(args.out_dir, "region_partition_raw.tsv"), sep="\t")
        summary = summarize(raw, args.out_dir)
        plot_sample(raw, summary, args.out_dir)
        with open(os.path.join(args.out_dir, "README.md"), "w", encoding="utf-8") as fh:
            fh.write(README)
        print(f"[partition] summaries rebuilt -> {args.out_dir}")
        return

    genes = load_genes(args.data, args.pair_id, args.n_genes, args.seed,
                       gene_list=args.gene_list)
    scorer = Scorer(args.run_dir, device=args.device, batch_size=args.batch_size,
                    threads=args.threads)
    budget = scorer.cfg.data.mrnabert_budget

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
        rows.extend(build_rows(row, budget, i, args.pair_id, args.reps, args.seed))
    raw = pd.DataFrame(rows)
    print(f"[partition] {len(genes)} genes -> {len(raw)} mutants")

    pred = scorer.predict(raw, freeze_context=True,
                          ref_context=ref_ctx[raw["ref_idx"].to_numpy()])
    raw["te_ref"] = ref_te[raw["ref_idx"].to_numpy()]
    raw["predicted_TE"] = pred
    raw["delta_te"] = raw["predicted_TE"] - raw["te_ref"]
    raw = raw.drop(columns=["utr5_sequence", "cds_sequence", "utr3_sequence"])
    raw.to_csv(os.path.join(args.out_dir, "region_partition_raw.tsv"),
               sep="\t", index=False)

    summary = summarize(raw, args.out_dir)
    plot_sample(raw, summary, args.out_dir)
    with open(os.path.join(args.out_dir, "README.md"), "w", encoding="utf-8") as fh:
        fh.write(README)
    print(f"[partition] outputs -> {args.out_dir}")


if __name__ == "__main__":
    main()
