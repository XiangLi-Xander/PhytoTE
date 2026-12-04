"""Predict a whole TE matrix from a TPM matrix + sequence table (plan A).

Feed a trained PhytoTE checkpoint a gene x condition TPM matrix and the gene
sequences; get back a gene x condition predicted-TE matrix.  Inference is
cell-wise (each (gene, condition) row is scored independently, exactly like
PhytoTE), so the result is numerically identical to running ``src.predict``
per cell -- the value here is the matrix interface.

Example
-------
    python scripts/predict_matrix.py \
        --output_dir runs/final_main_markers \
        --sequences data/sequences.tsv \
        --tpm data/tpm.tsv \
        --out runs/te_matrix.tsv

    # conditions never seen in training: also pass the ortholog map so the
    # marker panel is rebuilt from this matrix
    python scripts/predict_matrix.py --output_dir .../runs/final_main_markers \
        --sequences data/sequences.tsv --tpm data/new_tpm.tsv \
        --orthologs data/translation_panel/orthologs_all.tsv \
        --species my_sp --out runs/te_matrix_new.tsv
"""
from __future__ import annotations

import argparse
import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

import pandas as pd  # noqa: E402

from ptm import matrix_io  # noqa: E402
from ptm.predictor import predict_cells, resolve_device  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--output_dir", required=True, help="trained PhytoTE checkpoint dir")
    p.add_argument("--sequences", required=True, help="TSV with tx_id + 5'UTR/CDS/3'UTR")
    p.add_argument("--tpm", required=True, help="TPM matrix: wide (gene x condition) or long")
    p.add_argument("--out", required=True, help="output TE matrix (wide) or long table")
    p.add_argument("--markers", default=None,
                   help="marker table for the conditions (needed if the checkpoint uses markers)")
    p.add_argument("--orthologs", default=None,
                   help="ortholog table; derive markers from --tpm with --species")
    p.add_argument("--species", default=None, help="species tag in the ortholog table")
    p.add_argument("--panel", default=None,
                   help="optional file listing panel ath gene ids to keep (one per line)")
    p.add_argument("--format", choices=("wide", "long"), default="wide", help="TPM input format")
    p.add_argument("--gene-col", default=None)
    p.add_argument("--condition-col", default=None)
    p.add_argument("--value-col", default=None)
    p.add_argument("--conditions", nargs="*", default=None, help="subset of conditions to score")
    p.add_argument("--genes", nargs="*", default=None, help="subset of genes to score")
    p.add_argument("--key-prefix", default="", help="prefix added to condition ids")
    p.add_argument("--long-out", action="store_true", help="write long (gene, condition, TE) instead")
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--device", default=None)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    device = resolve_device(args.device)

    seq_df = matrix_io.read_sequences(args.sequences)
    tpm = matrix_io.read_matrix(args.tpm, fmt=args.format, gene_col=args.gene_col,
                                condition_col=args.condition_col, value_col=args.value_col)
    print(f"[matrix] TPM {tpm.shape[0]} genes x {tpm.shape[1]} conditions; "
          f"sequences for {len(seq_df)} genes")

    markers_path = args.markers
    if markers_path is None and args.orthologs and args.species:
        panel = None
        if args.panel:
            panel = [ln.strip() for ln in open(args.panel) if ln.strip()]
        marker_table = matrix_io.derive_markers(
            tpm, args.orthologs, args.species, panel_ids=panel,
            key_prefix=args.key_prefix)
        markers_path = os.path.join(
            os.path.dirname(os.path.abspath(args.out)), "_derived_markers.tsv")
        os.makedirs(os.path.dirname(os.path.abspath(markers_path)), exist_ok=True)
        marker_table.to_csv(markers_path, sep="\t", index=False)
        print(f"[matrix] derived {marker_table.shape[1] - 2} markers for "
              f"{len(marker_table)} conditions -> {markers_path}")

    cells = matrix_io.expand_cells(
        tpm, seq_df,
        condition_filter=args.conditions,
        gene_filter=args.genes)
    print(f"[matrix] scoring {len(cells)} cells")
    if cells.empty:
        raise SystemExit("no (gene, condition) cells to score; check ids/overlap")

    preds = predict_cells(cells, args.output_dir, device,
                          batch_size=args.batch_size, markers_path=markers_path)

    if args.long_out:
        out = cells[["tx_id", "pair_id"]].copy()
        out["predicted_TE"] = preds
        out.to_csv(args.out, sep="\t", index=False)
    else:
        mat = matrix_io.reassemble(cells["tx_id"], cells["pair_id"], preds)
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        mat.to_csv(args.out, sep="\t")
        print(f"[matrix] wrote TE matrix {mat.shape[0]} genes x {mat.shape[1]} conditions "
              f"-> {args.out}")


if __name__ == "__main__":
    main()
