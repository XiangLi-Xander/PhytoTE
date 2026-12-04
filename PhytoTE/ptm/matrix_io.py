"""Matrix I/O for the PhytoTE matrix->matrix wrapper (plan A).

PhytoTE predicts one scalar TE per (gene, condition) cell.  This module turns a
gene x condition TPM matrix plus a sequence table into the per-cell rows the
existing checkpoint consumes, and turns the predictions back into a matrix.

Nothing here changes the model: the condition representation is still whatever
the checkpoint was trained with (marker PCA or a condition embedding).
"""
from __future__ import annotations

import os
import sys
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

PHYTO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PHYTO_ROOT not in sys.path:
    sys.path.insert(0, PHYTO_ROOT)

from src.data import clean_sequence  # noqa: E402  (vendored PhytoTE code)


def read_sequences(path: str, id_col: str = "tx_id") -> pd.DataFrame:
    """Load a sequence table.

    Accepts either the PhytoTE layout
    (``tx_id, utr5_sequence, cds_sequence, utr3_sequence``) or the RiboNN layout
    (``tx_id, tx_sequence, utr5_size, cds_size``).
    """
    df = pd.read_csv(path, sep="\t")
    if {"utr5_sequence", "cds_sequence", "utr3_sequence"} <= set(df.columns):
        pass
    elif {"tx_sequence", "utr5_size", "cds_size"} <= set(df.columns):
        u5 = df["utr5_size"].astype(int).to_numpy()
        cds = df["cds_size"].astype(int).to_numpy()
        tx = df["tx_sequence"].astype(str).to_numpy()
        df["utr5_sequence"] = [s[:a] for s, a in zip(tx, u5)]
        df["cds_sequence"] = [s[a:a + b] for s, a, b in zip(tx, u5, cds)]
        df["utr3_sequence"] = [s[a + b:] for s, a, b in zip(tx, u5, cds)]
    else:
        raise ValueError(
            "sequence table needs (utr5_sequence, cds_sequence, utr3_sequence) "
            "or (tx_sequence, utr5_size, cds_size)"
        )
    if id_col not in df.columns:
        df[id_col] = [f"tx{i}" for i in range(len(df))]
    df = df.drop_duplicates(subset=[id_col]).reset_index(drop=True)
    for col in ("utr5_sequence", "cds_sequence", "utr3_sequence"):
        df[col] = df[col].map(clean_sequence)
    return df[[id_col, "utr5_sequence", "cds_sequence", "utr3_sequence"]].rename(
        columns={id_col: "tx_id"})


def read_matrix(path: str, fmt: str = "wide", gene_col: Optional[str] = None,
                condition_col: Optional[str] = None,
                value_col: Optional[str] = None) -> pd.DataFrame:
    """Read a gene x condition matrix (wide) or long table -> wide DataFrame.

    Returned frame: index = gene id, columns = condition ids, values = float.
    """
    df = pd.read_csv(path, sep="\t")
    if fmt == "wide":
        gene_col = gene_col or df.columns[0]
        mat = df.set_index(gene_col)
        mat.index = mat.index.astype(str)
        mat = mat.apply(pd.to_numeric, errors="coerce")
        return mat
    gene_col = gene_col or df.columns[0]
    condition_col = condition_col or df.columns[1]
    value_col = value_col or df.columns[2]
    df[value_col] = pd.to_numeric(df[value_col], errors="coerce")
    mat = df.pivot_table(index=gene_col, columns=condition_col,
                         values=value_col, aggfunc="first")
    mat.index = mat.index.astype(str)
    return mat


def read_te_matrix(path: str, fmt: str = "wide", **kw) -> pd.DataFrame:
    """Ground-truth TE matrix (same shapes as :func:`read_matrix`)."""
    return read_matrix(path, fmt=fmt, **kw)


# ---------------------------------------------------------------------- #
# marker panel from a matrix (for conditions not in a marker table)
# ---------------------------------------------------------------------- #
def derive_markers(tpm: pd.DataFrame, orthologs: str, species: str,
                   panel_ids: Optional[List[str]] = None,
                   key_prefix: str = "") -> pd.DataFrame:
    """Build a marker table from ``tpm`` using the ortholog map of ``species``.

    Mirrors ``PhytoTE/scripts/build_markers_from_tpm.py``: keeps reciprocal
    best hits (or a single best hit) and reports each panel gene's TPM.
    """
    from scripts.build_translation_markers import norm_gene_id  # PhytoTE
    ortho = pd.read_csv(orthologs, sep="\t")
    ortho = ortho[ortho["species"] == species]
    if ortho.empty:
        raise ValueError(f"no orthologs for species '{species}' in {orthologs}")
    if "reciprocal_best_hit" in ortho.columns:
        rbh = ortho[ortho["reciprocal_best_hit"].astype(bool)]
        if not rbh.empty:
            ortho = rbh
    gene_to_ath: Dict[str, str] = {}
    for _, r in ortho.iterrows():
        gene_to_ath.setdefault(norm_gene_id(r["gene_id"]), str(r["ath_gene_id"]))
    if panel_ids is not None:
        keep = set(panel_ids)
        gene_to_ath = {g: a for g, a in gene_to_ath.items() if a in keep}

    # map the matrix index onto panel genes
    mat = tpm.copy()
    mat.index = [norm_gene_id(g) for g in mat.index]
    rows = {}
    for ath in sorted(set(gene_to_ath.values())):
        members = [g for g, a in gene_to_ath.items() if a == ath and g in mat.index]
        if not members:
            continue
        rows[ath] = mat.loc[members].apply(pd.to_numeric, errors="coerce").max(axis=0)
    marker = pd.DataFrame(rows)  # index = conditions
    marker.index.name = "pair_id"
    marker.insert(0, "species", species)
    out = marker.reset_index()
    out["pair_id"] = key_prefix + out["pair_id"].astype(str)
    return out


# ---------------------------------------------------------------------- #
# cell expansion / reassembly
# ---------------------------------------------------------------------- #
def expand_cells(tpm: pd.DataFrame, seq_df: pd.DataFrame,
                 condition_filter: Optional[List[str]] = None,
                 gene_filter: Optional[List[str]] = None) -> pd.DataFrame:
    """Long table with one row per (gene, condition) cell that has a TPM value.

    Columns: ``tx_id, pair_id, utr5_sequence, cds_sequence, utr3_sequence,
    abundance``.  Genes without a sequence are skipped.
    """
    seq = seq_df.set_index("tx_id")
    for col in ("utr5_sequence", "cds_sequence", "utr3_sequence"):
        if col in seq.columns:
            seq[col] = seq[col].map(clean_sequence)
    genes = list(tpm.index)
    if gene_filter is not None:
        genes = [g for g in genes if g in set(gene_filter)]
    genes = [g for g in genes if g in seq.index]
    conditions = list(tpm.columns)
    if condition_filter is not None:
        conditions = [c for c in conditions if c in set(condition_filter)]

    records = []
    for cond in conditions:
        col = pd.to_numeric(tpm[cond], errors="coerce")
        sub = col.loc[genes].dropna()
        for gene, value in sub.items():
            row = seq.loc[gene]
            records.append((gene, cond, row["utr5_sequence"], row["cds_sequence"],
                            row["utr3_sequence"], float(value)))
    return pd.DataFrame.from_records(
        records,
        columns=["tx_id", "pair_id", "utr5_sequence", "cds_sequence",
                 "utr3_sequence", "abundance"],
    )


def reassemble(tx_ids, conditions, predictions) -> pd.DataFrame:
    """(n,) predictions in (gene, condition) row order -> wide matrix."""
    df = pd.DataFrame({"tx_id": np.asarray(tx_ids),
                       "pair_id": np.asarray(conditions),
                       "TE": np.asarray(predictions)})
    return df.pivot_table(index="tx_id", columns="pair_id", values="TE",
                          aggfunc="first").sort_index()
