#!/usr/bin/env python
"""Build the per-(gene, condition) PhytoTE table for condition-aware training.

Same TPM/TE definition as ``build_te_from_genome.py`` but with
``--aggregate pair`` semantics: one row per (gene, condition) instead of one
pooled row per gene. Splits are assigned **per gene** (not per row) so the same
gene never appears in two splits (no leakage across conditions).

Output columns (TSV)::

    species  tx_id(gene)  pair_id(condition)  utr5_sequence  cds_sequence
    utr3_sequence  abundance  TE  split

``tx_id`` is the gene id (stable across conditions) so the frozen-BERT cache,
which is keyed by ``tx_id``, can be shared by all condition rows of a gene.

Usage
-----
    python scripts/build_pair_dataset.py
    python scripts/build_pair_dataset.py --tags ath zma --jobs 4
"""
from __future__ import annotations

import argparse
import os
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Dict, List

import numpy as np
import pandas as pd

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "scripts"))
sys.path.insert(0, PROJECT_ROOT)

import build_te_from_counts as bt  # noqa: E402
import build_te_from_genome as bg  # noqa: E402
from build_combined_dataset import SPECIES, organism_names  # noqa: E402


def build_one(
    tag: str,
    spec: Dict[str, str],
    counts_path: str,
    min_rpf: float,
    min_rna: float,
    clip_quantile: float,
    val_frac: float,
    test_frac: float,
    seed: int,
    max_cond: int,
) -> pd.DataFrame:
    for key in ("genome", "gtf"):
        ref = os.path.join(PROJECT_ROOT, spec[key])
        if not os.path.exists(ref):
            raise SystemExit(f"[{tag}] missing {key}: {ref} (run scripts/download_refs.py)")

    raw = bt.load_counts(counts_path, ",".join(organism_names(spec)))
    genes = set(raw["gene_id"].unique())
    tx_info, seqnames = bg.scan_gtf(os.path.join(PROJECT_ROOT, spec["gtf"]), genes)
    if not tx_info:
        raise SystemExit(f"[{tag}] no GTF transcripts matched the counts gene IDs")
    genome = bg.read_genome(os.path.join(PROJECT_ROOT, spec["genome"]), seqnames)
    seq_df = bg.longest_per_gene(bg.pick_transcripts_genome(genome, tx_info))

    lengths = pd.DataFrame(
        {
            "gene_id": seq_df["gene_id"],
            "tx_len": seq_df["cds_sequence"].str.len()
            + seq_df["utr5_sequence"].str.len()
            + seq_df["utr3_sequence"].str.len(),
            "cds_len": seq_df["cds_sequence"].str.len(),
        }
    )
    counts = bt.compute_tpm_and_te(raw, lengths, min_rpf, min_rna)
    # per (gene, condition): keep pair_id (the condition) alongside the target.
    pair = counts.rename(columns={"pair_te": "TE"})[["pair_id", "gene_id", "abundance", "TE"]].copy()

    df = pair.merge(
        seq_df.rename(columns={"tx_id": "transcript_id"}), on="gene_id", how="inner"
    )
    if df.empty:
        raise SystemExit(f"[{tag}] no overlap between counts and transcripts")

    if clip_quantile and 0 < clip_quantile < 1:
        lo, hi = df["TE"].quantile([1 - clip_quantile, clip_quantile])
        df["TE"] = df["TE"].clip(lo, hi)
    df["TE"] = np.log2(df["TE"].clip(lower=1e-9))

    # cap the number of conditions kept per gene (controls the total row count)
    if max_cond and max_cond > 0:
        before = len(df)
        df = (
            df.groupby("gene_id", group_keys=False)
            .apply(lambda g: g.sample(n=min(len(g), max_cond), random_state=seed))
            .reset_index(drop=True)
        )
        print(f"[{tag}] capped conditions/gene to {max_cond}: {before} -> {len(df)} rows", flush=True)

    # gene-level split (no leakage across a gene's conditions)
    uniq = df["gene_id"].drop_duplicates().to_numpy()
    rng = np.random.RandomState(seed)
    rng.shuffle(uniq)
    n_test = int(round(len(uniq) * test_frac))
    n_val = int(round(len(uniq) * val_frac))
    split_of = {}
    for g in uniq[:n_val]:
        split_of[g] = "valid"
    for g in uniq[n_val : n_val + n_test]:
        split_of[g] = "test"

    df["split"] = df["gene_id"].map(lambda g: split_of.get(g, "train"))
    df = df.rename(columns={"gene_id": "tx_id"})
    df.insert(0, "species", tag)
    out = df[["species", "tx_id", "pair_id", "utr5_sequence", "cds_sequence",
              "utr3_sequence", "abundance", "TE", "split"]]
    print(f"[{tag}] {len(out)} rows, {out['tx_id'].nunique()} genes, "
          f"{out['pair_id'].nunique()} conditions", flush=True)
    return out


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--counts", default=os.path.join(PROJECT_ROOT, "data", "rpf_rna_pairs_counts.csv.gz"))
    p.add_argument("--tags", nargs="*", default=list(SPECIES))
    p.add_argument("--out", default=os.path.join(PROJECT_ROOT, "data", "te_combined_pair.tsv"))
    p.add_argument("--min-rpf", type=float, default=10.0)
    p.add_argument("--min-rna", type=float, default=10.0)
    p.add_argument("--clip-quantile", type=float, default=0.999)
    p.add_argument("--val-frac", type=float, default=0.15)
    p.add_argument("--test-frac", type=float, default=0.15)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--jobs", type=int, default=4)
    p.add_argument("--max-conditions-per-gene", type=int, default=0,
                   help="cap conditions kept per gene (0 = keep all); controls total rows")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    n_by_org = pd.read_csv(args.counts, usecols=["organism"], dtype=str, low_memory=False)["organism"].value_counts().to_dict()

    todo = []
    for tag in args.tags:
        if tag not in SPECIES:
            raise SystemExit(f"Unknown tag '{tag}'")
        spec = SPECIES[tag]
        if sum(n_by_org.get(o, 0) for o in organism_names(spec)) == 0:
            print(f"[skip] {tag}: no counts rows", flush=True)
            continue
        todo.append(tag)

    print(f"[build] {len(todo)} species (jobs={args.jobs}): {todo}", flush=True)
    parts: List[pd.DataFrame] = []

    def _job(tag: str) -> pd.DataFrame:
        return build_one(tag, SPECIES[tag], args.counts, args.min_rpf, args.min_rna,
                         args.clip_quantile, args.val_frac, args.test_frac, args.seed,
                         args.max_conditions_per_gene)

    jobs = max(1, int(args.jobs))
    if jobs == 1:
        for tag in todo:
            parts.append(_job(tag))
    else:
        with ThreadPoolExecutor(max_workers=jobs) as ex:
            futures = {ex.submit(_job, tag): tag for tag in todo}
            for fut in as_completed(futures):
                tag = futures[fut]
                try:
                    parts.append(fut.result())
                except Exception as exc:  # noqa: BLE001
                    raise SystemExit(f"[{tag}] build failed: {exc}")

    if not parts:
        raise SystemExit("Nothing built")

    combined = pd.concat(parts, ignore_index=True)
    combined = combined.sample(frac=1.0, random_state=args.seed).reset_index(drop=True)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    combined.to_csv(args.out, sep="\t", index=False)
    print(f"\n[combine] wrote {len(combined)} rows to {args.out}", flush=True)
    print("rows per split:\n", combined["split"].value_counts().to_string())
    print("genes per split:\n",
          combined.groupby("split")["tx_id"].nunique().to_string())
    print("condition overlap train/test (should be all):",
          combined.loc[combined.split != "train", "pair_id"].nunique(),
          "of", combined["pair_id"].nunique())


if __name__ == "__main__":
    main()
