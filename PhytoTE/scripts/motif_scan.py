#!/usr/bin/env python
"""Sliding-window motif scan for PhytoTE.

Method
------
A 9-nt window is slid across the modelled mRNA regions and replaced by
``AAAAAAAAA``.  The mutant is scored against the reference and
``ΔTE = pred(mutant) - pred(reference)`` is recorded.

* 5'UTR : first 150 nt, 9-nt windows, step 3
* CDS   : 3-codon (9-nt) windows, step 1 codon; only modelled CDS blocks
* 3'UTR : first 40 + last 40 nt, 9-nt windows, step 3

The start codon (CDS positions 0-2) and the stop codon (3'UTR positions 0-2)
are **never replaced**.  Windows overlapping them are skipped.

Candidate motifs are the 9-mers with the largest mean |ΔTE|; 6-mer enrichment
in the top 5% of windows is reported as a second, position-independent view.

Usage
-----
    python scripts/motif_scan.py --n-genes 20 --threads 8
    python scripts/motif_scan.py --n-genes 3 --smoke
    python scripts/motif_scan.py --summarize-only

Outputs
-------
    runs/motif_scan_sample/
        windows.tsv
        summary/region_summary.tsv
        summary/position_summary.tsv
        summary/nine_mer_summary.tsv
        summary/kmer_enrichment.tsv
        summary/top_windows.tsv
        figures/fig_motif_scan_sample.png/pdf
        README.md
"""
from __future__ import annotations

import argparse
import os
import sys
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)

from seq_attribution import (  # noqa: E402
    Scorer,
    clean,
    load_genes,
    modeled_utr_ranges,
    split_codons,
    utr_block,
)

FILL = "A" * 9
BASES = "ACGT"
COMP = str.maketrans("ACGT", "TGCA")


def reverse_complement(seq: str) -> str:
    return seq.translate(COMP)[::-1]


def translate(seq: str) -> str:
    from seq_attribution import CODON_AA, split_codons as sc

    return "".join(CODON_AA.get(c, "?") for c in sc(seq))


def windows_for_gene(row, budget, window: int = 9, step: int = 3) -> List[dict]:
    u5 = clean(row.utr5_sequence)
    cds = clean(row.cds_sequence)
    u3 = clean(row.utr3_sequence)
    codons = split_codons(cds)
    n_cod = len(codons)
    out: List[dict] = []

    def add(region: str, start: int, end: int, seq: str, region_len: int,
            **extra) -> None:
        if len(seq) != window or set(seq) - set(BASES):
            return
        out.append({
            "gene": row.gene,
            "region": region,
            "start": int(start),
            "end": int(end),
            "region_len": int(region_len),
            "rel_pos": float(start) / max(1, region_len),
            "window_seq": seq,
            "gc_window": sum(c in "GC" for c in seq) / len(seq),
            **extra,
        })

    # 5'UTR: modelled prefix
    L5 = min(len(u5), int(budget.utr5))
    for s in range(0, max(0, L5 - window + 1), step):
        add("5utr", s, s + window, u5[s:s + window], L5)

    # CDS: contiguous modelled blocks, 3-codon windows
    start, end = int(budget.cds_start), int(budget.cds_end)
    blocks = [(0, n_cod)] if n_cod <= start + end else [(0, start), (n_cod - end, n_cod)]
    for a, b in blocks:
        # never start a window at codon 0 (start codon)
        for j in range(max(a, 1), max(a, b - 2)):
            if j + 2 >= b:
                break
            s_nt, e_nt = 3 * j, 3 * (j + 3)
            if e_nt > len(cds) or s_nt < 3:
                continue
            add("cds", s_nt, e_nt, cds[s_nt:e_nt], 3 * n_cod,
                codon_start=j, codon_seq=cds[s_nt:e_nt],
                aa_ref=translate(cds[s_nt:e_nt]))

    # 3'UTR: first/last modelled blocks, never overlap the stop codon
    for a, b in modeled_utr_ranges(len(u3), int(budget.utr3_start),
                                   int(budget.utr3_end),
                                   block=utr_block(budget, "utr3")):
        region = "3utr_start" if a == 0 else "3utr_end"
        for s in range(a, max(a, b - window + 1), step):
            e = s + window
            if s < 3 < e or s <= 2:
                continue  # overlaps the stop codon
            add(region, s, e, u3[s:e], len(u3))

    return out


def scan_gene(row, budget, ref_idx: int, pair_id: str, window: int,
              step: int) -> List[dict]:
    u5 = clean(row.utr5_sequence)
    cds = clean(row.cds_sequence)
    u3 = clean(row.utr3_sequence)
    rows = []
    for w in windows_for_gene(row, budget, window, step):
        s, e = w["start"], w["end"]
        u5m, cdsm, u3m = u5, cds, u3
        if w["region"] == "5utr":
            u5m = u5[:s] + FILL + u5[e:]
        elif w["region"] == "cds":
            cdsm = cds[:s] + FILL + cds[e:]
        else:
            u3m = u3[:s] + FILL + u3[e:]
        rows.append({
            "tx_id": f"{row.gene}::{w['region']}::{s}",
            "ref_idx": ref_idx,
            "utr5_sequence": u5m,
            "cds_sequence": cdsm,
            "utr3_sequence": u3m,
            "abundance": float(row.abundance),
            "pair_id": pair_id,
            **w,
        })
    return rows


def summarize(scan: pd.DataFrame, out_dir: str) -> Dict[str, pd.DataFrame]:
    summary_dir = os.path.join(out_dir, "summary")
    os.makedirs(summary_dir, exist_ok=True)
    scan = scan.copy()
    scan["abs_delta_te"] = scan["delta_te"].abs()

    region = (scan.groupby("region")["delta_te"]
              .agg(n="count", mean_delta="mean", median_delta="median",
                   mean_abs=lambda x: np.mean(np.abs(x)),
                   median_abs=lambda x: np.median(np.abs(x)))
              .reset_index())
    region.to_csv(os.path.join(summary_dir, "region_summary.tsv"),
                  sep="\t", index=False)

    pos = scan.copy()
    pos["bin"] = pos.groupby("region")["rel_pos"].transform(
        lambda x: pd.qcut(x.rank(method="first"), q=min(10, max(1, x.nunique())),
                          labels=False, duplicates="drop")
    )
    position = (pos.groupby(["region", "bin"])["delta_te"]
                .agg(n="count", mean_abs=lambda x: np.mean(np.abs(x)),
                     sem=lambda x: np.std(np.abs(x)) / max(1, np.sqrt(len(x))))
                .reset_index())
    position.to_csv(os.path.join(summary_dir, "position_summary.tsv"),
                    sep="\t", index=False)

    def nine_table(sub: pd.DataFrame) -> pd.DataFrame:
        tab = (sub.groupby("window_seq")["delta_te"]
               .agg(n="count", mean_delta="mean", median_delta="median",
                    mean_abs=lambda x: np.mean(np.abs(x)),
                    median_abs=lambda x: np.median(np.abs(x)))
               .reset_index()
               .sort_values(["mean_abs", "n"], ascending=[False, False]))
        tab["gc"] = tab["window_seq"].map(
            lambda s: sum(c in "GC" for c in s) / len(s)
        )
        return tab

    nine = nine_table(scan)
    nine.to_csv(os.path.join(summary_dir, "nine_mer_summary.tsv"),
                sep="\t", index=False)
    nine_by_region = {}
    for reg in ("5utr", "cds", "3utr_start", "3utr_end"):
        sub = scan[scan["region"] == reg]
        if sub.empty:
            continue
        tab = nine_table(sub)
        tab.to_csv(os.path.join(summary_dir, f"nine_mer_summary_{reg}.tsv"),
                   sep="\t", index=False)
        nine_by_region[reg] = tab

    top = scan.sort_values("abs_delta_te", ascending=False).head(500)
    top.to_csv(os.path.join(summary_dir, "top_windows.tsv"),
               sep="\t", index=False)

    # 6-mer enrichment: top 5% windows vs all windows.
    thr = scan["abs_delta_te"].quantile(0.95)
    top_set = scan[scan["abs_delta_te"] >= thr]
    from collections import Counter
    from scipy.stats import fisher_exact

    def kmers(seqs: Sequence[str], k: int = 6) -> Counter:
        c = Counter()
        for s in seqs:
            for i in range(0, len(s) - k + 1):
                c[s[i:i + k]] += 1
        return c

    top_counts = kmers(top_set["window_seq"])
    all_counts = kmers(scan["window_seq"])
    n_top, n_all = len(top_set), len(scan)
    enr = []
    for kmer, a in top_counts.items():
        b = all_counts[kmer]
        c = n_top - a
        d = n_all - b
        if b < 2:
            continue
        odds, p = fisher_exact([[a, c], [d, b]], alternative="greater")
        enr.append({"kmer": kmer, "top": a, "all": b,
                    "odds_ratio": odds, "p": p})
    enrich = pd.DataFrame(enr).sort_values(["p", "odds_ratio"]).head(100)
    enrich.to_csv(os.path.join(summary_dir, "kmer_enrichment.tsv"),
                  sep="\t", index=False)
    return {"region": region, "position": position, "nine": nine,
            "nine_by_region": nine_by_region, "top": top, "enrich": enrich}


def plot_sample(scan: pd.DataFrame, sums: Dict[str, pd.DataFrame],
                out_dir: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    fig_dir = os.path.join(out_dir, "figures")
    os.makedirs(fig_dir, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    ax = axes.ravel()
    colors = {"5utr": "#4C72B0", "cds": "#DD8452",
              "3utr_start": "#55A868", "3utr_end": "#C44E52"}

    # A. region summary
    region = sums["region"]
    order = [r for r in ("5utr", "cds", "3utr_start", "3utr_end")
             if r in set(region["region"])]
    region = region.set_index("region").reindex(order).dropna()
    ax[0].bar(np.arange(len(region)), region["mean_abs"],
              color=[colors.get(r, "0.5") for r in region.index])
    ax[0].set_xticks(np.arange(len(region)))
    ax[0].set_xticklabels(region.index, rotation=20)
    ax[0].set_ylabel("mean |ΔTE|")
    ax[0].set_title("A  Region summary (9-nt -> AAAAAAAAA)")

    # helper: top 9-mers for one region
    def top_table(region_name: str):
        tab = sums.get("nine_by_region", {}).get(region_name)
        if tab is None or tab.empty:
            return None
        cand = tab[tab["n"] >= 3]
        if len(cand) < 5:
            cand = tab
        return cand.head(12).iloc[::-1]

    # B. CDS
    cand = top_table("cds")
    if cand is not None:
        labels = [f"{s}  (n={n})" for s, n in zip(cand["window_seq"], cand["n"])]
        ax[1].barh(np.arange(len(cand)), cand["mean_abs"], color=colors["cds"])
        ax[1].set_yticks(np.arange(len(cand)))
        ax[1].set_yticklabels(labels, fontsize=8, family="monospace")
        ax[1].set_xlabel("mean |ΔTE|")
        ax[1].set_title("B  CDS top 9-mers")
    else:
        ax[1].text(0.5, 0.5, "no CDS windows", ha="center")
        ax[1].axis("off")

    # C. 5'UTR
    cand = top_table("5utr")
    if cand is not None:
        labels = [f"{s}  (n={n})" for s, n in zip(cand["window_seq"], cand["n"])]
        ax[2].barh(np.arange(len(cand)), cand["mean_abs"], color=colors["5utr"])
        ax[2].set_yticks(np.arange(len(cand)))
        ax[2].set_yticklabels(labels, fontsize=8, family="monospace")
        ax[2].set_xlabel("mean |ΔTE|")
        ax[2].set_title("C  5'UTR top 9-mers")
    else:
        ax[2].text(0.5, 0.5, "no 5'UTR windows", ha="center")
        ax[2].axis("off")

    # D. 3'UTR start + end
    parts = []
    for reg in ("3utr_start", "3utr_end"):
        tab = sums.get("nine_by_region", {}).get(reg)
        if tab is not None and not tab.empty:
            tab = tab.copy()
            tab["subregion"] = reg
            parts.append(tab)
    if parts:
        cand = pd.concat(parts, ignore_index=True).sort_values(
            ["mean_abs", "n"], ascending=[False, False]
        ).head(12).iloc[::-1]
        labels = [f"{s}  (n={n}, {r})" for s, n, r in
                  zip(cand["window_seq"], cand["n"], cand["subregion"])]
        ax[3].barh(np.arange(len(cand)), cand["mean_abs"],
                   color=[colors.get(r, "0.5") for r in cand["subregion"]])
        ax[3].set_yticks(np.arange(len(cand)))
        ax[3].set_yticklabels(labels, fontsize=8, family="monospace")
        ax[3].set_xlabel("mean |ΔTE|")
        ax[3].set_title("D  3'UTR top 9-mers (start/end)")
    else:
        ax[3].text(0.5, 0.5, "no 3'UTR windows", ha="center")
        ax[3].axis("off")

    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(fig_dir, f"fig_motif_scan_sample.{ext}"),
                    dpi=300, bbox_inches="tight")
    plt.close(fig)


README = """# Sliding-window motif scan (sample workflow)

## Method

A **9-nt window** is slid across the modelled mRNA regions and replaced by
`AAAAAAAAA`.  The mutant is scored against the reference:

```text
ΔTE = pred(mutant) - pred(reference)      # log2 TE
```

The 9-mer in each window is the candidate motif.  Windows are generated and
summarised **separately for 5'UTR, CDS, 3'UTR start and 3'UTR end**:
`nine_mer_summary_<region>.tsv`.  The figure shows CDS, 5'UTR and 3'UTR
candidates in separate panels.  `kmer_enrichment.tsv` gives a pooled 6-mer
view (underpowered at small sample sizes).

## Windows

| region | range | step |
|---|---|---|
| 5'UTR | first 150 nt | 3 nt |
| CDS | first 220 + last 60 codons; 3-codon (9-nt) windows | 1 codon |
| 3'UTR | first 40 + last 40 nt | 3 nt |

**Excluded:** any window overlapping the start codon (CDS positions 0-2) or the
stop codon (3'UTR positions 0-2).  The stop codon is the first three bases of
the 3'UTR in this dataset.

## Data

- *Arabidopsis thaliana*, condition `GSE104028|col0aseq`, test split
- `--n-genes` TE-stratified genes (default 20)
- Fixed abundance and marker vector; context frozen to the reference values
- Fill sequence: `AAAAAAAAA` (hard-coded)

## Outputs

```text
runs/motif_scan_sample/
├── windows.tsv
├── summary/region_summary.tsv
├── summary/position_summary.tsv
├── summary/nine_mer_summary.tsv
├── summary/nine_mer_summary_5utr.tsv
├── summary/nine_mer_summary_cds.tsv
├── summary/nine_mer_summary_3utr_start.tsv
├── summary/nine_mer_summary_3utr_end.tsv
├── summary/kmer_enrichment.tsv
├── summary/top_windows.tsv
├── figures/fig_motif_scan_sample.png/pdf
└── README.md
```

## Caveats

- In-silico prediction; TE is not measured.
- Replacing 9 nt with poly(A) changes GC and may create/destroy codon signals;
  context is frozen to isolate the sequence tower.
- A 9-mer's effect depends on its position and the surrounding sequence; the
  9-mer ranking is exploratory, not a causal motif claim.
- This is a sample; scale up only after inspecting the figure.
"""


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", default=os.path.join(ROOT, "runs", "motif_scan_sample"))
    ap.add_argument("--data", default=os.path.join(ROOT, "data", "te_combined_pair_k3.tsv"))
    ap.add_argument("--run-dir", default=os.path.join(ROOT, "runs", "final_main_markers"))
    ap.add_argument("--pair-id", default="GSE104028|col0aseq")
    ap.add_argument("--gene-list", default=None,
                    help="shared gene table; overrides --n-genes")
    ap.add_argument("--n-genes", type=int, default=20)
    ap.add_argument("--window", type=int, default=9)
    ap.add_argument("--step", type=int, default=3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--summarize-only", action="store_true")
    args = ap.parse_args()
    if args.smoke:
        args.n_genes = min(args.n_genes, 3)
        args.batch_size = min(args.batch_size, 8)
        args.threads = min(args.threads, 8)
    if args.window != 9:
        raise SystemExit("This workflow fixes the fill motif at 9 nt (AAAAAAAAA).")

    os.makedirs(args.out_dir, exist_ok=True)
    if args.summarize_only:
        scan = pd.read_csv(os.path.join(args.out_dir, "windows.tsv"), sep="\t")
        scan["abs_delta_te"] = scan["delta_te"].abs()
        sums = summarize(scan, args.out_dir)
        plot_sample(scan, sums, args.out_dir)
        with open(os.path.join(args.out_dir, "README.md"), "w", encoding="utf-8") as fh:
            fh.write(README)
        print(f"[motif] summaries rebuilt -> {args.out_dir}")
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
        rows.extend(scan_gene(row, budget, i, args.pair_id, args.window, args.step))
    scan = pd.DataFrame(rows)
    print(f"[motif] {len(genes)} genes -> {len(scan)} windows")

    pred = scorer.predict(scan, freeze_context=True,
                          ref_context=ref_ctx[scan["ref_idx"].to_numpy()])
    scan["te_ref"] = ref_te[scan["ref_idx"].to_numpy()]
    scan["predicted_TE"] = pred
    scan["delta_te"] = scan["predicted_TE"] - scan["te_ref"]
    scan = scan.drop(columns=["utr5_sequence", "cds_sequence", "utr3_sequence"])
    scan.to_csv(os.path.join(args.out_dir, "windows.tsv"), sep="\t", index=False)
    scan["abs_delta_te"] = scan["delta_te"].abs()

    sums = summarize(scan, args.out_dir)
    plot_sample(scan, sums, args.out_dir)
    with open(os.path.join(args.out_dir, "README.md"), "w", encoding="utf-8") as fh:
        fh.write(README)
    print(f"[motif] outputs -> {args.out_dir}")


if __name__ == "__main__":
    main()
