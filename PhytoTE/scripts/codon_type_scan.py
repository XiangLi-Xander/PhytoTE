#!/usr/bin/env python
"""Codon-type scan for PhytoTE (sample workflow).

Question
--------
Which *type* of codon has the largest effect on predicted TE?

Design
------
For every codon type ``c`` we **delete all modelled occurrences** of ``c`` in a
gene (three nucleotides each, preserving the reading frame) and score the
mutant.  This is a "codon knockout": it measures the collective contribution of
a codon, in contrast to single-codon substitutions.

Special types
-------------
* ``start_del`` : delete the ATG at codon 0.  It is excluded from the
  internal-ATG deletion scan.
* ``stop_del``  : delete the stop codon.  The stop codon is the first three
  bases of the 3'UTR (the CDS in this dataset does **not** contain it).
* ``--operation replace`` restores the older synonymous-replacement scan.

Usage
-----
    python scripts/codon_type_scan.py --n-genes 50 --threads 8
    python scripts/codon_type_scan.py --n-genes 5 --smoke

Outputs
-------
    runs/codon_type_scan_sample/
        scan.tsv
        summary/codon_type_summary.tsv
        summary/codon_type_ranking.tsv
        figures/fig_codon_type_scan_sample.png/pdf
        README.md
"""
from __future__ import annotations

import argparse
import os
import sys
from typing import Dict, List

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)

from seq_attribution import (  # noqa: E402
    BASES,
    CODON_AA,
    CODONS,
    STOP_CODONS,
    SYNONYMS,
    CodonUsage,
    Scorer,
    clean,
    load_genes,
    modeled_codon_indices,
    split_codons,
)

SENSE_CODONS = [c for c in CODONS if c not in STOP_CODONS]
TARGET_STOP_LOSS = "GCT"
TARGET_START_ALT = "CTG"
TARGET_START_NON = "AGG"


def choose_target(codon: str, usage: CodonUsage) -> str:
    """One synonymous representative that maximises the change from ``codon``."""
    syns = [c for c in SYNONYMS.get(codon, [codon]) if c != codon]
    if not syns:
        return codon
    alt = usage.max_change(codon)
    if alt == codon:
        # Equal-usage families: pick the synonym with the largest rank gap.
        alt = max(syns, key=lambda c: abs(usage.rank(c) - usage.rank(codon)))
    return alt


def scan_gene(gene: str, row, usage: CodonUsage, budget, ref_idx: int,
              pair_id: str, operation: str = "delete") -> List[dict]:
    u5 = clean(row.utr5_sequence)
    cds = clean(row.cds_sequence)
    u3 = clean(row.utr3_sequence)
    codons = split_codons(cds)
    n_cod = len(codons)
    modelled = modeled_codon_indices(n_cod, budget)
    modelled_set = set(modelled)
    rows: List[dict] = []

    def add(kind: str, codon: str, target: str, n_occ: int,
            new_codons: List[str] | None = None, new_u3: str | None = None,
            detail: str = "", synonymous: bool = True) -> None:
        rows.append({
            "tx_id": f"{gene}::{kind}::{codon}::{target}",
            "gene": gene,
            "type": kind,
            "codon": codon,
            "target": target,
            "n_occurrences": n_occ,
            "detail": detail,
            "synonymous": bool(synonymous),
            "usage_class": usage.usage_class(codon) if len(codon) == 3 else "",
            "gc_ref": (codon.count("G") + codon.count("C")) / 3.0 if len(codon) == 3 else np.nan,
            "gc_target": (target.count("G") + target.count("C")) / 3.0 if len(target) == 3 else np.nan,
            "w_ref": usage.rank(codon) if len(codon) == 3 else np.nan,
            "w_target": usage.rank(target) if len(target) == 3 else np.nan,
            "utr5_sequence": u5,
            "cds_sequence": "".join(new_codons) if new_codons is not None else cds,
            "utr3_sequence": new_u3 if new_u3 is not None else u3,
            "abundance": float(row.abundance),
            "pair_id": pair_id,
            "ref_idx": ref_idx,
        })

    # sense codons: delete or replace all modelled occurrences
    for c in SENSE_CODONS:
        idx = [j for j in modelled if j != 0 and codons[j] == c]
        if not idx:
            continue
        if operation == "delete":
            drop = set(idx)
            new = [codon for j, codon in enumerate(codons) if j not in drop]
            add("sense_del", c, "DEL", len(idx), new_codons=new,
                synonymous=False, detail="codon_deleted")
            continue
        target = choose_target(c, usage)
        synonymous = target != c and CODON_AA.get(target) == CODON_AA.get(c)
        if len(SYNONYMS.get(c, [c])) == 1:
            # M (ATG) and W (TGG) have no synonymous codon: use a fixed
            # non-synonymous target so that all 61 sense codons get a row.
            target = "GCT"
            synonymous = False
        new = list(codons)
        for j in idx:
            new[j] = target
        add("sense" if synonymous else "sense_nonsyn", c, target, len(idx),
            new_codons=new, synonymous=synonymous,
            detail="" if synonymous else "no_synonymous_target")

    # start codon
    if codons and codons[0] == "ATG":
        if operation == "delete":
            add("start_del", "ATG", "DEL", 1, new_codons=codons[1:],
                synonymous=False, detail="start_deleted")
        else:
            for target, detail in ((TARGET_START_ALT, "alternative_start"),
                                   (TARGET_START_NON, "non_start")):
                new = list(codons)
                new[0] = target
                add("start", "ATG", target, 1, new_codons=new, detail=detail)

    # stop codon: first three bases of the 3'UTR
    stop = u3[:3]
    if stop in STOP_CODONS:
        if operation == "delete":
            add("stop_del", stop, "DEL", 1, new_u3=u3[3:],
                synonymous=False, detail="stop_deleted")
        else:
            others = [s for s in ("TAA", "TAG", "TGA") if s != stop]
            add("stop_swap", stop, others[0], 1,
                new_u3=others[0] + u3[3:], detail="stop_retained")
            add("stop_loss", stop, TARGET_STOP_LOSS, 1,
                new_u3=TARGET_STOP_LOSS + u3[3:], detail="stop_lost")

    return rows


def summarize(scan: pd.DataFrame, out_dir: str) -> pd.DataFrame:
    summary_dir = os.path.join(out_dir, "summary")
    os.makedirs(summary_dir, exist_ok=True)
    scan = scan.copy()
    scan["abs_delta_te"] = scan["delta_te"].abs()
    scan["abs_per_occurrence"] = scan["abs_delta_te"] / scan["n_occurrences"].clip(lower=1)

    g = scan.groupby(["type", "codon", "target"], dropna=False)
    summary = g.agg(
        n_genes=("gene", "nunique"),
        n_measurements=("delta_te", "size"),
        mean_delta=("delta_te", "mean"),
        median_delta=("delta_te", "median"),
        sd_delta=("delta_te", "std"),
        mean_abs=("abs_delta_te", "mean"),
        median_abs=("abs_delta_te", "median"),
        mean_n_occurrences=("n_occurrences", "mean"),
        mean_abs_per_occurrence=("abs_per_occurrence", "mean"),
        usage_class=("usage_class", "first"),
        gc_ref=("gc_ref", "first"),
        gc_target=("gc_target", "first"),
        w_ref=("w_ref", "first"),
        w_target=("w_target", "first"),
    ).reset_index()
    summary.to_csv(os.path.join(summary_dir, "codon_type_summary.tsv"),
                   sep="\t", index=False)

    ranking = summary.sort_values(["mean_abs", "n_genes"],
                                  ascending=[False, False]).reset_index(drop=True)
    ranking.to_csv(os.path.join(summary_dir, "codon_type_ranking.tsv"),
                   sep="\t", index=False)

    # Explicit 61-sense-codon ranking (all codons present, even if not observed).
    sense_rank = summary[summary["type"].isin(
        ["sense", "sense_nonsyn", "sense_del"]
    )].copy()
    sense_rank = pd.DataFrame({"codon": SENSE_CODONS}).merge(
        sense_rank, on="codon", how="left"
    )
    sense_rank["rank_total"] = sense_rank["mean_abs"].rank(
        ascending=False, method="min", na_option="bottom"
    ).astype(int)
    sense_rank["rank_per_occurrence"] = sense_rank["mean_abs_per_occurrence"].rank(
        ascending=False, method="min", na_option="bottom"
    ).astype(int)
    # Primary ranking: per-codon effect, not confounded by how often the codon
    # happens to occur in the sampled genes.
    sense_rank["rank"] = sense_rank["rank_per_occurrence"]
    sense_rank = sense_rank.sort_values(["rank", "codon"]).reset_index(drop=True)
    sense_rank.to_csv(os.path.join(summary_dir, "codon61_ranking.tsv"),
                      sep="\t", index=False)

    # 61 sense codons + 3 stop codons, all ranked together.
    stop_type = "stop_del" if (summary["type"] == "stop_del").any() else "stop_loss"
    stop_rank = summary[summary["type"] == stop_type].copy()
    stop_rank["class"] = "stop"
    sense_rank["class"] = "sense"
    combined = pd.concat([sense_rank, stop_rank], ignore_index=True)
    combined["rank_all"] = combined["mean_abs_per_occurrence"].rank(
        ascending=False, method="min", na_option="bottom"
    ).astype(int)
    combined = combined.sort_values(["rank_all", "codon"]).reset_index(drop=True)
    combined.to_csv(os.path.join(summary_dir, "codon64_ranking.tsv"),
                    sep="\t", index=False)
    return combined


def plot_sample(scan: pd.DataFrame, ranking: pd.DataFrame, out_dir: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig_dir = os.path.join(out_dir, "figures")
    os.makedirs(fig_dir, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(15, 11))
    ax = axes.ravel()

    colors = {"sense": "#4C72B0", "sense_del": "#4C72B0",
              "sense_nonsyn": "#8172B2", "start": "#DD8452",
              "start_del": "#DD8452", "stop_swap": "#55A868",
              "stop_loss": "#C44E52", "stop_del": "#C44E52"}

    # A. all 61 sense codons + 3 stop codons, ranked by per-codon effect
    r = ranking.dropna(subset=["mean_abs_per_occurrence"]).sort_values(
        "mean_abs_per_occurrence", ascending=False
    )
    x = np.arange(1, len(r) + 1)
    is_stop = r["type"].eq("stop_del")
    is_sense = ~is_stop
    ax[0].scatter(x[is_sense], r.loc[is_sense, "mean_abs_per_occurrence"], s=28,
                  color=colors["sense"], label="61 sense codons", zorder=3)
    ax[0].scatter(x[is_stop], r.loc[is_stop, "mean_abs_per_occurrence"], s=42,
                  color=colors["stop_del"], marker="X", label="stop codons",
                  zorder=4)
    ax[0].plot(x, r["mean_abs_per_occurrence"], color="0.7", lw=0.8, zorder=1)
    ax[0].set_xlabel("codon rank (1 = largest per-codon effect)")
    ax[0].set_ylabel("mean |ΔTE| per occurrence (log2)")
    ax[0].set_title("A  61 sense + 3 stop codons: deletion effect")
    for pos, (_, row) in enumerate(r.head(12).iterrows(), start=1):
        ax[0].annotate(row["codon"], (pos, row["mean_abs_per_occurrence"]),
                       xytext=(3, 5), textcoords="offset points", fontsize=8)
    ax[0].legend(frameon=False, loc="upper right")

    # B. GC content of the source codon vs per-codon effect
    usage_colors = {"optimal": "#DD8452", "intermediate": "#4C72B0",
                    "rare": "#C44E52", "unobserved": "0.6", "stop": "0.3"}
    sense_only = r[~r["type"].eq("stop_del")]
    for cls, sub in sense_only.dropna(subset=["gc_ref"]).groupby("usage_class"):
        ax[1].scatter(sub["gc_ref"], sub["mean_abs_per_occurrence"], s=28,
                      color=usage_colors.get(cls, "0.5"), label=cls, alpha=0.85)
    ax[1].set_xlabel("GC content of source codon")
    ax[1].set_ylabel("mean |ΔTE| per occurrence")
    ax[1].set_title("B  Per-codon effect vs. GC / usage class")
    ax[1].legend(frameon=False, fontsize=8)
    for _, row in r.head(8).iterrows():
        ax[1].annotate(row["codon"], (row["gc_ref"], row["mean_abs_per_occurrence"]),
                       xytext=(3, 4), textcoords="offset points", fontsize=8)

    # C. start / stop / sense comparison, normalised per replacement
    type_summary = (scan.assign(per=(scan["delta_te"].abs()
                                     / scan["n_occurrences"].clip(lower=1)))
                    .groupby("type")["per"]
                    .agg(["mean", "sem", "count"]).reset_index())
    order = [t for t in ("start_del", "start", "stop_del", "stop_loss",
                         "stop_swap", "sense_del", "sense", "sense_nonsyn")
             if t in set(type_summary["type"])]
    type_summary = type_summary.set_index("type").reindex(order).dropna()
    ax[2].bar(np.arange(len(type_summary)), type_summary["mean"],
              yerr=type_summary["sem"],
              color=[colors.get(t, "0.5") for t in type_summary.index])
    ax[2].scatter(np.repeat(np.arange(len(type_summary)), 1),
                  type_summary["mean"], color="k", s=8, zorder=3)
    ax[2].set_xticks(np.arange(len(type_summary)))
    ax[2].set_xticklabels(type_summary.index, rotation=20)
    ax[2].set_ylabel("mean |ΔTE| per replacement")
    ax[2].set_title("C  Start / stop / sense")

    # D. effect vs number of replacements
    for t in ("sense_del", "sense", "sense_nonsyn", "start_del", "start",
              "stop_del", "stop_swap", "stop_loss"):
        sub = scan[scan["type"] == t]
        if sub.empty:
            continue
        ax[3].scatter(sub["n_occurrences"], sub["abs_delta_te"],
                      s=12, alpha=0.55, label=t, color=colors.get(t, "0.5"))
    ax[3].set_xscale("log")
    ax[3].set_xlabel("number of codons changed")
    ax[3].set_ylabel("|ΔTE|")
    ax[3].set_title("D  Effect vs. number of changed codons")
    ax[3].legend(frameon=False, fontsize=8)

    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(fig_dir, f"fig_codon_type_scan_sample.{ext}"),
                    dpi=300, bbox_inches="tight")
    plt.close(fig)


README = """# Codon-type scan (sample workflow)

## Question

**Which codon has the largest effect on PhytoTE-predicted TE when it is deleted?**

The default operation is **codon deletion**, not substitution.  For every codon
`c` we delete **all modelled occurrences** of `c` (three nucleotides each, so
the reading frame is preserved), then score the mutant against the reference.
The resulting `codon61_ranking.tsv` ranks all 61 sense codons by **mean |ΔTE|
per deleted codon**.

The three stop codons are deleted too: the stop codon is the first three bases
of the 3'UTR, and `stop_del` removes those three bases.  `codon64_ranking.tsv`
combines the 61 sense codons and the 3 stop codons in one ranking.  Start-codon
deletion is a separate type (`start_del`), because it removes the initiation
codon rather than an internal codon.

`--operation replace` restores the older synonymous-replacement scan (useful as
a control, but not the primary analysis).

## Data

- Species: *Arabidopsis thaliana*
- Condition: `GSE104028|col0aseq` (test split)
- Genes: `--n-genes` (default 50), TE-stratified
- Fixed abundance and marker vector; context frozen to the reference values
- Modelled windows: 5'UTR first 150 nt, CDS first 220 + last 60 codons,
  3'UTR first 40 + last 40 nt

## Special codon types (deletion mode)

| type | where | operation |
|---|---|---|
| `sense_del` | CDS, all modelled occurrences except codon 0 | delete the codon (3 nt) |
| `start_del` | CDS codon 0 (`ATG`) | delete the start codon |
| `stop_del` | 3'UTR first 3 nt | delete the stop codon |

In replacement mode (`--operation replace`) the types are `sense`,
`sense_nonsyn`, `start`, `stop_swap` and `stop_loss`.

**Important:** in this dataset the CDS ends with a sense codon; the stop codon
is the first three bases of the 3'UTR.  The model therefore sees the stop as
three 3'UTR bases, not as a codon token.  Despite this representation, stop
deletion is the strongest single class in the current sample (see results).

## Metrics and ranking

- `delta_te = pred(mutant) - pred(reference)` (log2 TE)
- `abs_delta_te = |delta_te|`
- `abs_per_occurrence = abs_delta_te / n_occurrences`
- **Primary ranking**: `rank_per_occurrence`, i.e. mean |ΔTE| per deleted codon.
  This is not confounded by how often a codon happens to occur in the sample.
- **Secondary ranking**: `rank_total`, i.e. mean |ΔTE| per gene (the collective
  contribution of that codon to the whole transcript).  Total effects correlate
  with `n_occurrences` (panel D), so use them only for "which codon contributes
  most to a gene", not for "which codon is intrinsically more potent".

## Run

```bash
# sample (50 genes), deletion is the default
python scripts/codon_type_scan.py --n-genes 50 --threads 8

# smoke
python scripts/codon_type_scan.py --n-genes 5 --smoke

# control: synonymous replacement instead of deletion
python scripts/codon_type_scan.py --n-genes 50 --operation replace
```

## Outputs

```text
runs/codon_type_scan_sample/
├── scan.tsv
├── summary/codon_type_summary.tsv
├── summary/codon_type_ranking.tsv
├── summary/codon61_ranking.tsv      # 61 sense codons, ranked
├── summary/codon64_ranking.tsv      # 61 sense + 3 stop codons, ranked
├── figures/fig_codon_type_scan_sample.png/pdf
└── README.md
```

`codon61_ranking.tsv` columns: `rank, codon, target, n_genes, mean_abs,
median_abs, mean_delta, mean_n_occurrences, mean_abs_per_occurrence,
usage_class, gc_ref, ...`.  `target` is `DEL` in deletion mode.

## Caveats

- Predictions are in-silico; TE is predicted, not measured.
- Deleting all occurrences of a codon is a strong perturbation; effects grow
  with `n_occurrences` (panel D), so always report the per-occurrence metric.
- The target codon is one representative (`max_change`); a full scan should
  repeat with optimal / rare / GC-matched targets.
- Stop codon identity is not explicitly represented by the model.
- This is a sample workflow; scale up only after inspecting the sample figure.
"""


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", default=os.path.join(ROOT, "runs", "codon_type_scan_sample"))
    ap.add_argument("--data", default=os.path.join(ROOT, "data", "te_combined_pair_k3.tsv"))
    ap.add_argument("--run-dir", default=os.path.join(ROOT, "runs", "final_main_markers"))
    ap.add_argument("--pair-id", default="GSE104028|col0aseq")
    ap.add_argument("--gene-list", default=None,
                    help="shared gene table; overrides --n-genes")
    ap.add_argument("--n-genes", type=int, default=50)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--operation", choices=("delete", "replace"), default="delete",
                    help="delete codons (default) or replace them by a synonym")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--summarize-only", action="store_true",
                    help="reuse scan.tsv and only rebuild summaries/figures")
    args = ap.parse_args()
    if args.smoke:
        args.n_genes = min(args.n_genes, 5)
        args.batch_size = min(args.batch_size, 8)
        args.threads = min(args.threads, 8)

    os.makedirs(args.out_dir, exist_ok=True)
    if args.summarize_only:
        scan = pd.read_csv(os.path.join(args.out_dir, "scan.tsv"), sep="\t")
        ranking = summarize(scan, args.out_dir)
        plot_sample(scan, ranking, args.out_dir)
        with open(os.path.join(args.out_dir, "README.md"), "w", encoding="utf-8") as fh:
            fh.write(README)
        print(f"[scan] summaries/figures rebuilt -> {args.out_dir}")
        return
    genes = load_genes(args.data, args.pair_id, args.n_genes, args.seed,
                       gene_list=args.gene_list)
    usage = CodonUsage(genes["cds_sequence"])
    budget = None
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
        rows.extend(scan_gene(row.gene, row, usage, budget, i, args.pair_id,
                              operation=args.operation))
    scan = pd.DataFrame(rows)
    print(f"[scan] {len(genes)} genes -> {len(scan)} mutants")

    pred = scorer.predict(scan, freeze_context=True,
                          ref_context=ref_ctx[scan["ref_idx"].to_numpy()])
    scan["te_ref"] = ref_te[scan["ref_idx"].to_numpy()]
    scan["predicted_TE"] = pred
    scan["delta_te"] = scan["predicted_TE"] - scan["te_ref"]
    scan["abs_delta_te"] = scan["delta_te"].abs()
    scan = scan.drop(columns=["utr5_sequence", "cds_sequence", "utr3_sequence"])
    scan.to_csv(os.path.join(args.out_dir, "scan.tsv"), sep="\t", index=False)

    ranking = summarize(scan, args.out_dir)
    plot_sample(scan, ranking, args.out_dir)
    with open(os.path.join(args.out_dir, "README.md"), "w", encoding="utf-8") as fh:
        fh.write(README)
    print(f"[scan] outputs -> {args.out_dir}")


if __name__ == "__main__":
    main()
