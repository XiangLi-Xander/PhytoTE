"""Build the condition x translation-marker TPM table used by ``model.use_markers``.

For every species we recompute the RNA-seq TPM of that species' orthologs of the
Arabidopsis translation panel (``data/translation_panel/orthologs.tsv``), using
exactly the same length normalisation as the training abundance
(``(rna_count / tx_len) / sum_g * 1e6``; see ``scripts/build_te_from_counts.py``).

Output (TSV)::

    pair_id   species   AT4G18040   AT5G35620   ...

one row per condition (``study|pair_id``, the key used by the per-condition
training table), columns named by the Arabidopsis panel gene ids.

Usage
-----
    python scripts/build_translation_markers.py --ref-root /path/to/PhytoTE_archive
    python scripts/build_translation_markers.py --tags ath zma --jobs 4
"""
from __future__ import annotations

import argparse
import os
import re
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

DEFAULT_ORTHOLOGS = os.path.join(PROJECT_ROOT, "data", "translation_panel", "orthologs.tsv")
DEFAULT_OUT = os.path.join(PROJECT_ROOT, "data", "translation_markers.tsv")
DEFAULT_LEN_CACHE = os.path.join(PROJECT_ROOT, "data", "ref", "gene_lengths")


def norm_gene_id(value: object) -> str:
    """Normalise gene ids so orthologs (Ensembl pep) and counts/GTF join.

    Handles the representations seen across the references: the ``gene-`` prefix
    and transcript-style ``.3`` suffix (tomato SL4.0) and case differences
    (Chlamydomonas).
    """
    text = str(value)
    if text[:5].lower() == "gene-":
        text = text[5:]
    text = re.sub(r"\.\d+$", "", text)
    return text.upper()


def resolve_ref(rel: str, ref_root: str) -> str:
    for candidate in (os.path.join(ref_root, rel), os.path.join(PROJECT_ROOT, rel)):
        if os.path.exists(candidate):
            return candidate
    return os.path.join(PROJECT_ROOT, rel)


def gene_lengths(tag: str, spec: Dict[str, str], counts_path: str,
                 ref_root: str, cache_dir: str) -> pd.DataFrame:
    """(gene_id, tx_len, cds_len) for every annotated gene, cached per species."""
    cache = os.path.join(cache_dir, f"{tag}.tsv.gz")
    if os.path.exists(cache):
        return pd.read_csv(cache, sep="\t")

    genome_path = resolve_ref(spec["genome"], ref_root)
    gtf_path = resolve_ref(spec["gtf"], ref_root)
    for key, path in (("genome", genome_path), ("gtf", gtf_path)):
        if not os.path.exists(path):
            raise SystemExit(f"[{tag}] missing {key}: {path}")

    raw = bt.load_counts(counts_path, ",".join(organism_names(spec)))
    genes = set(raw["gene_id"].unique())
    tx_info, seqnames = bg.scan_gtf(gtf_path, genes)
    genome = bg.read_genome(genome_path, seqnames)
    seq_df = bg.longest_per_gene(bg.pick_transcripts_genome(genome, tx_info))
    lengths = pd.DataFrame({
        "gene_id": seq_df["gene_id"],
        "tx_len": seq_df["utr5_sequence"].str.len()
        + seq_df["cds_sequence"].str.len() + seq_df["utr3_sequence"].str.len(),
        "cds_len": seq_df["cds_sequence"].str.len(),
    })
    os.makedirs(cache_dir, exist_ok=True)
    lengths.to_csv(cache, sep="\t", index=False)
    print(f"[{tag}] cached {len(lengths)} gene lengths -> {cache}", flush=True)
    return lengths


def build_one(tag: str, spec: Dict[str, object], organisms: List[str], counts_path: str,
              marker_map: Dict[str, str], ref_root: str, cache_dir: str,
              min_rna: float) -> pd.DataFrame:
    lengths = gene_lengths(tag, spec, counts_path, ref_root, cache_dir)
    raw = bt.load_counts(counts_path, ",".join(organisms))
    counts = raw.merge(lengths, on="gene_id", how="inner")
    counts["rna_rate"] = counts["rna_count"] / counts["tx_len"].clip(lower=1)
    counts["rna_tpm"] = (
        counts["rna_rate"] / counts.groupby("pair_id")["rna_rate"].transform("sum") * 1e6
    )

    # keep the ortholog rows of our panel; map species gene -> ath panel gene
    inv: Dict[str, str] = {}
    for ath, sp_gene in marker_map.items():
        inv.setdefault(norm_gene_id(sp_gene), ath)
    counts["gid_norm"] = counts["gene_id"].map(norm_gene_id)
    sub = counts[counts["gid_norm"].isin(set(inv))].copy()
    sub["ath_gene_id"] = sub["gid_norm"].map(inv)
    sub["rna_tpm"] = sub["rna_tpm"].where(sub["rna_count"] >= min_rna)

    wide = sub.pivot_table(index="pair_id", columns="ath_gene_id",
                           values="rna_tpm", aggfunc="first")
    wide = wide.reindex(columns=sorted(marker_map.keys()))
    wide.insert(0, "species", tag)
    wide = wide.reset_index()
    print(f"[{tag}] {len(wide)} conditions, "
          f"{wide.drop(columns=['pair_id','species']).notna().any(axis=1).sum()} with >=1 marker",
          flush=True)
    return wide


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--counts", default=os.path.join(PROJECT_ROOT, "data", "rpf_rna_pairs_counts.csv.gz"))
    p.add_argument("--orthologs", default=DEFAULT_ORTHOLOGS)
    p.add_argument("--tags", nargs="*", default=list(SPECIES))
    p.add_argument("--ref-root", default=os.path.join(PROJECT_ROOT, "data", "ref"))
    p.add_argument("--genome", action="append", default=[],
                   help="tag=path override (new species, or a different assembly)")
    p.add_argument("--gtf", action="append", default=[],
                   help="tag=path override (new species, or a different annotation)")
    p.add_argument("--organism", action="append", default=[],
                   help="tag=name override of the counts-file organism label")
    p.add_argument("--length-cache", default=DEFAULT_LEN_CACHE)
    p.add_argument("--min-rna", type=float, default=10.0,
                   help="mask a marker below this raw RNA count (MAD floor)")
    p.add_argument("--nonrbh-min-pident", type=float, default=25.0,
                   help="min %% identity to accept a non-reciprocal (forward best) hit")
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument("--out", default=DEFAULT_OUT)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    ortho = pd.read_csv(args.orthologs, sep="\t")
    if "reciprocal_best_hit" in ortho.columns and ortho["reciprocal_best_hit"].any():
        # prefer reciprocal best hits; keep non-RBH only where a panel gene has none
        rbh = ortho[ortho["reciprocal_best_hit"].astype(bool)]
        rest = ortho[~ortho["reciprocal_best_hit"].astype(bool)]
        have = {(r["species"], r["ath_gene_id"]) for _, r in rbh.iterrows()}
        extra = rest[~rest.apply(lambda r: (r["species"], r["ath_gene_id"]) in have, axis=1)]
        ortho = pd.concat([rbh, extra], ignore_index=True)
    ortho = ortho.dropna(subset=["gene_id"])
    ortho = ortho[ortho["gene_id"].astype(str) != ""]

    def is_rbh(row) -> bool:
        return bool(row.get("reciprocal_best_hit", True))

    def pident(row) -> float:
        try:
            return float(row.get("pident", 0) or 0)
        except (TypeError, ValueError):
            return 0.0

    # accept reciprocal best hits always; accept a one-directional best hit only
    # above the identity threshold (species with no RBH still contribute markers)
    ortho = ortho[ortho.apply(
        lambda r: is_rbh(r) or pident(r) >= args.nonrbh_min_pident, axis=1)]

    by_tag: Dict[str, Dict[str, str]] = {}
    for tag in args.tags:
        sub = ortho[ortho["species"] == tag]
        mapping: Dict[str, str] = {}
        for _, r in sub.iterrows():
            mapping.setdefault(str(r["ath_gene_id"]), str(r["gene_id"]))
        by_tag[tag] = mapping
        print(f"[{tag}] {len(mapping)} panel genes mapped", flush=True)

    # Species spec + organism labels: registered species are used as-is; a new
    # species needs --genome/--gtf (and optionally --organism) overrides.
    genome_ov = dict(ov.split("=", 1) for ov in args.genome)
    gtf_ov = dict(ov.split("=", 1) for ov in args.gtf)
    organism_ov = dict(ov.split("=", 1) for ov in args.organism)

    def spec_and_organs(tag: str):
        base = dict(SPECIES.get(tag, {}))
        if tag not in SPECIES and (tag not in genome_ov or tag not in gtf_ov):
            raise SystemExit(
                f"[{tag}] unknown species: pass --genome {tag}=<fasta> --gtf {tag}=<gtf> "
                f"(and --organism {tag}=<counts organism label>)"
            )
        base["genome"] = genome_ov.get(tag, base.get("genome", ""))
        base["gtf"] = gtf_ov.get(tag, base.get("gtf", ""))
        if tag in organism_ov:
            organisms = [organism_ov[tag]]
        else:
            organisms = organism_names(base) if base else []
        return base, organisms

    specs = {tag: spec_and_organs(tag) for tag in args.tags}

    parts: List[pd.DataFrame] = []
    jobs = max(1, int(args.jobs))

    def _job(tag: str) -> pd.DataFrame:
        spec, organisms = specs[tag]
        return build_one(tag, spec, organisms, args.counts, by_tag[tag], args.ref_root,
                         args.length_cache, args.min_rna)

    todo = [t for t in args.tags if by_tag.get(t)]
    if jobs == 1:
        for tag in todo:
            parts.append(_job(tag))
    else:
        with ThreadPoolExecutor(max_workers=jobs) as ex:
            futures = {ex.submit(_job, t): t for t in todo}
            for fut in as_completed(futures):
                parts.append(fut.result())

    combined = pd.concat(parts, ignore_index=True)
    # column order: pair_id, species, panel genes (sorted)
    panel_cols = sorted({c for p in parts for c in p.columns if c not in ("pair_id", "species")})
    combined = combined[["pair_id", "species", *panel_cols]]
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    combined.to_csv(args.out, sep="\t", index=False)
    print(f"\n[markers] wrote {len(combined)} condition rows x {len(panel_cols)} markers to {args.out}")
    cov = combined[panel_cols].notna().mean().sort_values()
    print("lowest-coverage markers:\n", cov.head(8).to_string())


if __name__ == "__main__":
    main()
