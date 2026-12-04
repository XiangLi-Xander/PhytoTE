"""Table loading, split handling and cached design-matrix construction.

Uses exactly the same tables as PhytoTE
(``te_combined.tsv`` / ``te_{ath,zma,cre}.tsv`` / ``data/loso/*.tsv``) but the
feature side is the handcrafted extractor in :mod:`features`.
"""
from __future__ import annotations

import hashlib
import os
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from . import features as F


# --------------------------------------------------------------------------- #
# table loading
# --------------------------------------------------------------------------- #
def load_table(path: str, for_training: bool = True) -> pd.DataFrame:
    df = pd.read_csv(path, sep="\t")
    cols = set(df.columns)

    if not {"utr5_sequence", "cds_sequence", "utr3_sequence"} <= cols:
        if {"tx_sequence", "utr5_size", "cds_size"} <= cols:
            u5 = df["utr5_size"].astype(int).to_numpy()
            cds = df["cds_size"].astype(int).to_numpy()
            tx = df["tx_sequence"].astype(str).to_numpy()
            df["utr5_sequence"] = [s[:a] for s, a in zip(tx, u5)]
            df["cds_sequence"] = [s[a : a + b] for s, a, b in zip(tx, u5, cds)]
            df["utr3_sequence"] = [s[a + b :] for s, a, b in zip(tx, u5, cds)]
        else:
            raise ValueError("Need (utr5,cds,utr3)_sequence or tx_sequence+utr5_size+cds_size")

    if "tx_id" not in df.columns:
        df["tx_id"] = [f"tx{i}" for i in range(len(df))]

    for col in ("utr5_sequence", "cds_sequence", "utr3_sequence"):
        df[col] = df[col].map(F.clean_sequence)

    if "abundance" not in df.columns:
        raise ValueError("Input table must contain an 'abundance' column (TPM/FPKM).")
    df["abundance"] = pd.to_numeric(df["abundance"], errors="coerce").fillna(0.0)

    if for_training:
        if "TE" not in df.columns:
            raise ValueError("Training/evaluation tables must contain a 'TE' column.")
        df["TE"] = pd.to_numeric(df["TE"], errors="coerce")
        df = df[df["TE"].notna()].reset_index(drop=True)

    valid = df["cds_sequence"].str.len() % 3 == 0
    n_bad = int((~valid).sum())
    if n_bad:
        print(f"[data] dropping {n_bad} rows with CDS length not a multiple of 3")
    return df[valid].reset_index(drop=True)


def resolve_splits(
    df: pd.DataFrame, val_frac: float = 0.15, test_frac: float = 0.15, seed: int = 42
) -> pd.DataFrame:
    df = df.copy()
    if "split" in df.columns and {"train", "test"} <= set(df["split"].dropna().str.lower()):
        df["split"] = df["split"].str.lower().replace({"val": "valid"})
        return df
    n = len(df)
    rng = np.random.RandomState(seed)
    order = rng.permutation(n)
    n_test = int(round(n * test_frac))
    n_val = int(round(n * val_frac))
    split = np.array(["train"] * n, dtype=object)
    split[order[:n_val]] = "valid"
    split[order[n_val : n_val + n_test]] = "test"
    df["split"] = split
    return df


# --------------------------------------------------------------------------- #
# base-feature cache (independent of split / LOSO fold)
# --------------------------------------------------------------------------- #
def _cache_key(df: pd.DataFrame) -> str:
    h = hashlib.md5()
    h.update(f"v{F.FEATURE_VERSION}|".encode())
    h.update("\x1f".join(df["tx_id"].astype(str)).encode())
    return h.hexdigest()[:16]


def build_base_features(df: pd.DataFrame, cache_dir: Optional[str] = None) -> F.BaseFeatures:
    """Extract (or load from cache) the reference-free feature matrix."""
    os.makedirs(cache_dir, exist_ok=True) if cache_dir else None
    key = _cache_key(df)
    cache_file = os.path.join(cache_dir, f"base_{key}.npz") if cache_dir else None

    if cache_file and os.path.exists(cache_file):
        z = np.load(cache_file, allow_pickle=True)
        return F.BaseFeatures(
            X=z["X"], names=list(z["names"]), codon_counts=z["codon_counts"],
            aa_counts=z["aa_counts"],
        )

    seqs = {r: df[f"{r}_sequence"].tolist() for r in F.REGIONS}
    base = F.extract_base(seqs, df["abundance"].to_numpy())
    if cache_file:
        np.savez(
            cache_file, X=base.X, names=np.array(base.names, dtype=object),
            codon_counts=base.codon_counts, aa_counts=base.aa_counts,
        )
    return base


# --------------------------------------------------------------------------- #
# design matrix (base features + reference-dependent codon features)
# --------------------------------------------------------------------------- #
def build_design(
    df: pd.DataFrame,
    base: F.BaseFeatures,
    use_reference: bool = True,
    cai_w: Optional[np.ndarray] = None,
    is_opt: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, List[str], Dict[str, object]]:
    """Stack base features and (optionally) train-derived CAI features.

    CAI weights are estimated from the ``train`` split rows only, unless ready
    weights are passed in (used at prediction time). Returns ``(X, names, info)``
    where ``info`` carries the reference weights for later reuse.
    """
    X = base.X
    names = list(base.names)
    info: Dict[str, object] = {"cai_w": None, "is_opt": None}

    if use_reference:
        if cai_w is None or is_opt is None:
            train_mask = (df["split"].str.lower() == "train").to_numpy()
            if train_mask.sum() == 0:
                train_mask = np.ones(len(df), dtype=bool)
            if cai_w is None:
                cai_w = F.cai_reference_from_counts(base.codon_counts[train_mask])
            if is_opt is None:
                is_opt = F.optimal_codons_from_counts(base.codon_counts[train_mask])
        R, rn = F.reference_features(base.codon_counts, cai_w, is_opt)
        X = np.concatenate([X, R], axis=1)
        names = names + rn
        info["cai_w"] = np.asarray(cai_w, dtype=np.float64)
        info["is_opt"] = np.asarray(is_opt, dtype=bool)
    return X.astype(np.float32), names, info
