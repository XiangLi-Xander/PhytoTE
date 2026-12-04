"""Build the translation-marker table directly from a TPM matrix.

Unlike ``build_translation_markers.py`` (which recomputes TPM from the raw
counts file), this reads an *already computed* gene-level TPM matrix -- the
"bring your own expression matrix" path -- and extracts the panel genes'
orthologs.  Use it to score a new species / new experiment with an existing
checkpoint:

    # 1) orthologs for the new species (any protein FASTA)
    python scripts/find_translation_orthologs.py \
        --tags my_sp --proteome my_sp=my_species.pep.fa.gz \
        --out data/translation_panel/orthologs_mysp.tsv

    # 2) markers for the new TPM matrix
    python scripts/build_markers_from_tpm.py \
        --tpm my_tpm.tsv --species my_sp \
        --orthologs data/translation_panel/orthologs_mysp.tsv \
        --out my_markers.tsv

    # 3) predict with an existing checkpoint
    python -m src.predict --output_dir runs/final_main_markers \
        --input my_te_input.tsv --markers my_markers.tsv --output my_pred.tsv

Input
-----
* wide:  first column = gene id, every other column = one condition (sample);
* long:  ``--gene-col gene --condition-col sample --value-col TPM``.
"""
from __future__ import annotations

import argparse
import os
import re
import sys
from typing import Dict, List

import pandas as pd

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "scripts"))
sys.path.insert(0, PROJECT_ROOT)

from build_translation_markers import norm_gene_id  # noqa: E402

DEFAULT_ORTHOLOGS = os.path.join(PROJECT_ROOT, "data", "translation_panel", "orthologs.tsv")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tpm", required=True, help="TPM matrix (TSV)")
    p.add_argument("--species", required=True, help="species tag used in the ortholog table")
    p.add_argument("--orthologs", default=DEFAULT_ORTHOLOGS)
    p.add_argument("--format", choices=("wide", "long"), default="wide")
    p.add_argument("--gene-col", default=None, help="long format: gene column")
    p.add_argument("--condition-col", default=None, help="long format: condition column")
    p.add_argument("--value-col", default=None, help="long format: TPM column")
    p.add_argument("--key-prefix", default="", help="prefix added to the condition id to match pair_id")
    p.add_argument("--out", required=True)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    ortho = pd.read_csv(args.orthologs, sep="\t")
    ortho = ortho[ortho["species"] == args.species]
    if ortho.empty:
        raise SystemExit(f"no orthologs for species '{args.species}' in {args.orthologs}")
    if "reciprocal_best_hit" in ortho.columns:
        rbh = ortho[ortho["reciprocal_best_hit"].astype(bool)]
        ortho = rbh if not rbh.empty else ortho
    gene_to_ath: Dict[str, str] = {}
    for _, r in ortho.iterrows():
        gene_to_ath.setdefault(norm_gene_id(r["gene_id"]), str(r["ath_gene_id"]))
    markers: List[str] = sorted(set(gene_to_ath.values()))

    df = pd.read_csv(args.tpm, sep="\t")
    if args.format == "long":
        gene_col = args.gene_col or df.columns[0]
        cond_col = args.condition_col or df.columns[1]
        val_col = args.value_col or df.columns[2]
        df[gene_col] = df[gene_col].map(norm_gene_id)
        df = df[df[gene_col].isin(gene_to_ath)]
        df["ath"] = df[gene_col].map(gene_to_ath)
        wide = df.pivot_table(index=cond_col, columns="ath", values=val_col, aggfunc="first")
    else:
        gene_col = df.columns[0]
        df[gene_col] = df[gene_col].map(norm_gene_id)
        df = df[df[gene_col].isin(gene_to_ath)].copy()
        df["ath"] = df[gene_col].map(gene_to_ath)
        df = df.drop(columns=[gene_col]).groupby("ath").first()
        wide = df.T  # conditions x markers
        wide.index.name = "condition"

    wide = wide.reindex(columns=markers)
    wide.index.name = "pair_id"
    wide.insert(0, "species", args.species)
    out = wide.reset_index()
    out["pair_id"] = args.key_prefix + out["pair_id"].astype(str)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    out.to_csv(args.out, sep="\t", index=False)
    n_cond = len(out)
    cov = out[markers].notna().any(axis=1).mean() if n_cond else 0.0
    print(f"[markers] wrote {n_cond} conditions x {len(markers)} markers to {args.out} "
          f"({cov:.0%} of conditions have >=1 marker)")


if __name__ == "__main__":
    main()
