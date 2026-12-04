"""Data loading, feature engineering and encoder-specific inputs.

A training table is a tab-separated file with (at least) these columns:

    tx_id  utr5_sequence  cds_sequence  utr3_sequence  abundance  TE  [split]

Alternatively the RiboNN full-transcript layout is accepted:

    tx_id  tx_sequence  utr5_size  cds_size  abundance  TE  [split]

* ``abundance`` is the RNA-seq level (TPM or FPKM), used as model input.
* ``TE`` is the scalar target (only required for training/evaluation).
* ``split`` is optional (``train`` / ``valid`` / ``test``); a random split is
  created when it is absent.
"""
from __future__ import annotations

import math
import os
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from . import ml_features

N_REGIONS = 3
SPECIAL_REGION_ID = 3

# --------------------------------------------------------------------------- #
# context feature sets
# --------------------------------------------------------------------------- #
# Original hand-designed context: abundance + region lengths + region GCs.
DEFAULT_CONTEXT_FEATURE_NAMES = [
    "log_abundance",
    "log_utr5_len",
    "log_cds_len",
    "log_utr3_len",
    "log_tx_len",
    "gc_utr5",
    "gc_cds",
    "gc_utr3",
]
# Any other value selects a spec file written by
# scripts/sync_context_features.py (auto-selected ML top-K features).
DEFAULT_CONTEXT_SPEC = ml_features.DEFAULT_SPEC_PATH


def build_condition_vocab(df: pd.DataFrame, column: Optional[str] = None) -> Optional[Dict[str, int]]:
    """Deterministic condition -> index map (index 0 reserved for unknown).

    ``column`` is the condition identifier column (e.g. ``pair_id``). Returns
    ``None`` when the column is not configured/present, so condition-aware
    training is simply disabled.
    """
    if not column or column not in df.columns:
        return None
    values = sorted(df[column].astype(str).unique())
    return {v: i + 1 for i, v in enumerate(values)}


def compute_sample_weights(df: pd.DataFrame, cfg) -> Optional[np.ndarray]:
    """Per-sample training weights for balanced performance across abundance.

    ``data.weight_scheme``:
      * ``none``          -> no weighting (returns None);
      * ``inv_abundance`` -> ``w = 1 / (1 + abundance) ** data.weight_gamma``;
      * ``bin_balance``   -> split samples into ``data.weight_bins`` abundance
                             quantile bins and weight by ``1 / Var(target)``
                             within each bin. The weighted SSE then equals
                             ``sum_bin SS_res/SS_tot`` -- i.e. it directly
                             optimises the SUM of per-bin R^2, so low- and
                             high-expression bins are treated equally.

    Weights are normalised to mean 1. Fit on the TRAIN split only.
    """
    scheme = str(cfg.data.get("weight_scheme", "none") or "none").lower()
    if scheme in ("", "none"):
        return None
    ab = pd.to_numeric(df["abundance"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
    ab = np.maximum(ab, 0.0)
    lab = np.log1p(ab)
    if scheme == "inv_abundance":
        gamma = float(cfg.data.get("weight_gamma", 1.0) or 1.0)
        w = 1.0 / (1.0 + ab) ** gamma
    elif scheme == "bin_balance":
        n = int(cfg.data.get("weight_bins", 5) or 5)
        edges = np.quantile(lab, np.linspace(0.0, 1.0, n + 1))[1:-1]
        binid = np.clip(np.digitize(lab, edges), 0, n - 1)
        y = pd.to_numeric(df[cfg.data.get("target_column", "TE")], errors="coerce")
        y = y.fillna(y.mean()).to_numpy(dtype=float)
        w = np.ones(len(df), dtype=float)
        for b in range(n):
            m = binid == b
            if not m.any():
                continue
            var = float(((y[m] - y[m].mean()) ** 2).mean())
            w[m] = 1.0 / (var + 1e-8)
    else:
        raise ValueError(f"Unknown data.weight_scheme '{scheme}'")
    w = w / w.mean()
    return w.astype(np.float32)



def context_spec(spec_path: Optional[str] = None) -> Dict[str, object]:
    return ml_features.load_spec(spec_path or DEFAULT_CONTEXT_SPEC)


def context_feature_names(
    feature_set: Optional[str] = "default", spec_path: Optional[str] = None
) -> List[str]:
    """Names of the context features for a given feature set.

    ``default`` keeps the original hand-designed set. Any other value (e.g.
    ``ml_top8``) reads ``config/context_features.json`` written by
    ``scripts/sync_context_features.py`` and uses exactly those ML features.
    """
    if feature_set in (None, "default", "v1"):
        return list(DEFAULT_CONTEXT_FEATURE_NAMES)
    features = list(context_spec(spec_path)["features"])
    known = set(ml_features.all_feature_names())
    missing = [f for f in features if f not in known]
    if missing:
        raise ValueError(
            f"Spec features not supported by the ML extractor: {missing}"
        )
    return features


# Backwards-compatible aliases (the default set).
CONTEXT_FEATURE_NAMES = DEFAULT_CONTEXT_FEATURE_NAMES
CONTEXT_DIM = len(DEFAULT_CONTEXT_FEATURE_NAMES)


# --------------------------------------------------------------------------- #
# sequence helpers
# --------------------------------------------------------------------------- #
def clean_sequence(seq: object) -> str:
    if seq is None or (isinstance(seq, float) and math.isnan(seq)):
        return ""
    return str(seq).strip().upper().replace("U", "T").replace(" ", "")


def gc_content(seq: str) -> float:
    if not seq:
        return 0.0
    return sum(1 for c in seq if c in "GC") / len(seq)


def take_ends(seq: str, start: int, end: int) -> str:
    """Keep ``start`` leading and ``end`` trailing elements.

    Coordinates are nucleotides for raw sequences and codons for CDS token
    lists; callers pass the matching granularity.
    """
    if end <= 0:
        return seq[:start] if start and len(seq) > start else seq
    if len(seq) <= start + end:
        return seq
    return seq[:start] + seq[-end:]


def take_blocks(seq, width: int):
    """Front / middle / back blocks of ``width`` elements (nt or codons).

    The three blocks are concatenated in genomic order.  When the region is
    short enough for the blocks to overlap (``len <= 3 * width``) the whole
    region is returned once, so no element is duplicated.
    """
    if width <= 0:
        return seq
    n = len(seq)
    if n <= 3 * width:
        return seq
    mid = n // 2 - width // 2
    return seq[:width] + seq[mid:mid + width] + seq[-width:]


def codon_split(cds: str) -> List[str]:
    return [cds[i : i + 3] for i in range(0, len(cds) - 2, 3)]


# --------------------------------------------------------------------------- #
# dataframe loading
# --------------------------------------------------------------------------- #
def load_dataframe(path: str, for_training: bool = True) -> pd.DataFrame:
    df = pd.read_csv(path, sep="\t")
    cols = set(df.columns)

    if {"utr5_sequence", "cds_sequence", "utr3_sequence"} <= cols:
        pass
    elif {"tx_sequence", "utr5_size", "cds_size"} <= cols:
        u5 = df["utr5_size"].astype(int).to_numpy()
        cds = df["cds_size"].astype(int).to_numpy()
        tx = df["tx_sequence"].astype(str).to_numpy()
        df["utr5_sequence"] = [s[:a] for s, a in zip(tx, u5)]
        df["cds_sequence"] = [s[a : a + b] for s, a, b in zip(tx, u5, cds)]
        df["utr3_sequence"] = [s[a + b :] for s, a, b in zip(tx, u5, cds)]
    else:
        raise ValueError(
            "Input table must contain either (utr5_sequence, cds_sequence, "
            "utr3_sequence) or (tx_sequence, utr5_size, cds_size)."
        )

    if "tx_id" not in df.columns:
        df["tx_id"] = [f"tx{i}" for i in range(len(df))]

    for col in ("utr5_sequence", "cds_sequence", "utr3_sequence"):
        df[col] = df[col].map(clean_sequence)

    if "abundance" not in df.columns:
        raise ValueError("Input table must contain an 'abundance' column (TPM/FPKM).")
    df["abundance"] = pd.to_numeric(df["abundance"], errors="coerce").fillna(0.0)

    if for_training:
        if "TE" not in df.columns:
            raise ValueError("Training/evaluation tables must contain a 'TE' column.")
        df["TE"] = pd.to_numeric(df["TE"], errors="coerce")
        df = df[df["TE"].notna()].reset_index(drop=True)

    # Keep only valid CDS (length multiple of 3) without silently corrupting data.
    valid_cds = df["cds_sequence"].str.len() % 3 == 0
    n_dropped = int((~valid_cds).sum())
    if n_dropped:
        print(f"[data] dropping {n_dropped} rows whose CDS length is not a multiple of 3")
    df = df[valid_cds].reset_index(drop=True)

    return df


def assign_splits(df: pd.DataFrame, cfg, seed: int) -> pd.DataFrame:
    split_col = cfg.data.split_column
    if split_col in df.columns:
        present = set(df[split_col].dropna().str.lower().unique())
        if {"train", "test"} <= present:
            df[split_col] = df[split_col].str.lower()
            # accept "val" as an alias of "valid"
            df.loc[df[split_col] == "val", split_col] = "valid"
            return df

    n = len(df)
    rng = np.random.RandomState(seed)
    order = np.arange(n)
    rng.shuffle(order)
    n_test = int(round(n * cfg.data.test_frac))
    n_val = int(round(n * cfg.data.val_frac))
    split = np.array(["train"] * n, dtype=object)
    split[order[:n_val]] = "valid"
    split[order[n_val : n_val + n_test]] = "test"
    df = df.copy()
    df[split_col] = split
    return df


# --------------------------------------------------------------------------- #
# per-sample features
# --------------------------------------------------------------------------- #
def context_vector(row) -> np.ndarray:
    abundance = 0.0 if pd.isna(row.abundance) else float(row.abundance)
    l5 = len(row.utr5_sequence)
    lcds = len(row.cds_sequence)
    l3 = len(row.utr3_sequence)
    return np.array(
        [
            math.log1p(max(abundance, 0.0)),
            math.log1p(l5),
            math.log1p(lcds),
            math.log1p(l3),
            math.log1p(l5 + lcds + l3),
            gc_content(row.utr5_sequence),
            gc_content(row.cds_sequence),
            gc_content(row.utr3_sequence),
        ],
        dtype=np.float32,
    )


def compute_context_reference(
    df: pd.DataFrame,
    feature_set: Optional[str] = "default",
    spec_path: Optional[str] = None,
) -> Optional[Dict[str, object]]:
    """Fit any train-only reference statistics for the context features.

    Reference-dependent features (CAI / optimal / rare codons) require weights
    estimated on the TRAIN split only. Call this with the train split. Returns
    ``None`` for the default set and ``{}`` when no reference is needed.
    """
    if feature_set in (None, "default", "v1"):
        return None
    features = context_feature_names(feature_set, spec_path)
    if any(f in ml_features.REFERENCE_FEATURE_NAMES for f in features):
        return ml_features.make_reference(df)
    return {}


def compute_context_matrix(
    df: pd.DataFrame,
    feature_set: Optional[str] = "default",
    ref: Optional[Dict[str, object]] = None,
    spec_path: Optional[str] = None,
) -> np.ndarray:
    if feature_set in (None, "default", "v1"):
        if len(df) == 0:
            return np.zeros((0, CONTEXT_DIM), dtype=np.float32)
        return np.stack([context_vector(row) for row in df.itertuples(index=False)])
    features = context_feature_names(feature_set, spec_path)
    return ml_features.compute_context_matrix(df, features, ref=ref)


def encode_mrnabert(
    utr5: str,
    cds: str,
    utr3: str,
    budget,
    vocab: Dict[str, int],
) -> Tuple[np.ndarray, np.ndarray]:
    """Token ids + region ids for mRNABERT (UTR bases, CDS codons)."""
    if budget.get("mode", "ends") == "blocks":
        u5 = take_blocks(utr5, int(budget.utr5_block))
        codons = take_blocks(codon_split(cds), int(budget.cds_block))
        u3 = take_blocks(utr3, int(budget.utr3_block))
    else:
        u5 = take_ends(utr5, budget.utr5, 0)
        codons = codon_split(cds)
        if len(codons) > budget.cds_start + budget.cds_end:
            codons = codons[: budget.cds_start] + codons[-budget.cds_end :]
        u3 = take_ends(utr3, budget.utr3_start, budget.utr3_end)

    tokens = ["[CLS]"] + list(u5) + ["[SEP]"] + codons + ["[SEP]"] + list(u3) + ["[SEP]"]
    region_ids = (
        [SPECIAL_REGION_ID]
        + [0] * len(u5)
        + [SPECIAL_REGION_ID]
        + [1] * len(codons)
        + [SPECIAL_REGION_ID]
        + [2] * len(u3)
        + [SPECIAL_REGION_ID]
    )
    unk = vocab.get("[UNK]", 1)
    ids = [vocab.get(tok, unk) for tok in tokens]
    return np.asarray(ids, dtype=np.int64), np.asarray(region_ids, dtype=np.int64)


# --------------------------------------------------------------------------- #
# torch Dataset / collate
# --------------------------------------------------------------------------- #
class TEDataset(Dataset):
    def __init__(
        self,
        df: pd.DataFrame,
        cfg,
        vocab: Optional[Dict[str, int]] = None,
        context_mean: Optional[np.ndarray] = None,
        context_std: Optional[np.ndarray] = None,
        feature_set: Optional[str] = None,
        context_ref: Optional[Dict[str, object]] = None,
        condition_vocab: Optional[Dict[str, int]] = None,
        weights: Optional[np.ndarray] = None,
        marker_matrix: Optional[np.ndarray] = None,
    ):
        self.df = df.reset_index(drop=True)
        self.cfg = cfg
        self.vocab = vocab

        if vocab is None:
            raise ValueError("mRNABERT encoder requires a tokenizer vocabulary.")

        if feature_set is None:
            feature_set = cfg.data.get("context_features", "default")
        spec_path = cfg.data.get("context_features_file", DEFAULT_CONTEXT_SPEC)
        self.context_feature_set = feature_set
        self.context_feature_names = context_feature_names(feature_set, spec_path)
        dim = len(self.context_feature_names)

        raw = compute_context_matrix(self.df, feature_set, ref=context_ref, spec_path=spec_path)
        if context_mean is None:
            context_mean = raw.mean(axis=0) if len(raw) else np.zeros(dim, np.float32)
            context_std = raw.std(axis=0) if len(raw) else np.ones(dim, np.float32)
            context_std = np.where(context_std < 1e-6, 1.0, context_std)
        self.context_mean = np.asarray(context_mean, dtype=np.float32)
        self.context_std = np.asarray(context_std, dtype=np.float32)
        self.context = ((raw - self.context_mean) / self.context_std).astype(np.float32)

        has_target = cfg.data.get("target_column", "TE") in self.df.columns
        self.labels = (
            self.df[cfg.data.get("target_column", "TE")].astype(float).to_numpy()
            if has_target
            else np.full(len(self.df), np.nan, dtype=np.float32)
        )

        # Optional condition ids (single-output + condition-embedding recipe).
        self.condition_column = cfg.data.get("condition_column")
        self._condition = None
        if condition_vocab is not None and self.condition_column in self.df.columns:
            codes = self.df[self.condition_column].astype(str).map(condition_vocab)
            self._condition = codes.fillna(0).astype(np.int64).to_numpy()

        # Optional per-sample training weights (abundance bin-balance / inverse).
        self._weights = None if weights is None else np.asarray(weights, dtype=np.float32)

        # Optional condition-level translation-marker features (already transformed).
        self.marker_matrix = (
            None if marker_matrix is None else np.asarray(marker_matrix, dtype=np.float32)
        )

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, index: int) -> Dict[str, object]:
        row = self.df.iloc[index]
        item: Dict[str, object] = {
            "tx_id": str(row.tx_id),
            "context": torch.from_numpy(self.context[index]),
            "label": torch.tensor(self.labels[index], dtype=torch.float32),
        }
        cfg = self.cfg
        ids, region_ids = encode_mrnabert(
            row.utr5_sequence,
            row.cds_sequence,
            row.utr3_sequence,
            cfg.data.mrnabert_budget,
            self.vocab,
        )
        item["bert_ids"] = torch.from_numpy(ids)
        item["region_ids"] = torch.from_numpy(region_ids)
        if self._condition is not None:
            item["condition_id"] = torch.tensor(int(self._condition[index]), dtype=torch.long)
        if self._weights is not None:
            item["weight"] = torch.tensor(float(self._weights[index]), dtype=torch.float32)
        if self.marker_matrix is not None:
            item["marker_feats"] = torch.from_numpy(self.marker_matrix[index])
        return item


def make_collate():
    def collate(batch: List[Dict[str, object]]) -> Dict[str, torch.Tensor]:
        out: Dict[str, object] = {
            "tx_id": [b["tx_id"] for b in batch],
            "context": torch.stack([b["context"] for b in batch]),
            "label": torch.stack([b["label"] for b in batch]),
        }
        max_tok = max(len(b["bert_ids"]) for b in batch)
        ids = torch.zeros(len(batch), max_tok, dtype=torch.long)
        region_ids = torch.full((len(batch), max_tok), SPECIAL_REGION_ID, dtype=torch.long)
        mask = torch.zeros(len(batch), max_tok)
        for i, b in enumerate(batch):
            length = len(b["bert_ids"])
            ids[i, :length] = b["bert_ids"]
            region_ids[i, :length] = b["region_ids"]
            mask[i, :length] = 1.0
        out["bert_ids"] = ids
        out["region_ids"] = region_ids
        out["bert_mask"] = mask
        if batch and "condition_id" in batch[0]:
            out["condition_id"] = torch.stack([b["condition_id"] for b in batch])
        if batch and "weight" in batch[0]:
            out["weight"] = torch.stack([b["weight"] for b in batch])
        if batch and "marker_feats" in batch[0]:
            out["marker_feats"] = torch.stack([b["marker_feats"] for b in batch])
        return out

    return collate


# --------------------------------------------------------------------------- #
# frozen-BERT cache (skip the backbone during the frozen training stage)
# --------------------------------------------------------------------------- #
class BERTCache:
    """Memory-mapped frozen-mRNABERT token outputs written by build_bert_cache.py.

    ``tokens`` is an ``(N, T_max, hidden)`` float16 memmap so only the rows a
    batch touches are read. ``lengths`` / ``region_ids`` let the dataset slice a
    row without re-tokenising.
    """

    def __init__(self, cache_dir: str, in_ram: bool = False):
        idx_path = os.path.join(cache_dir, "index.npz")
        tok_path = os.path.join(cache_dir, "tokens.npy")
        if not os.path.exists(idx_path) or not os.path.exists(tok_path):
            raise FileNotFoundError(
                f"BERT cache not found in {cache_dir} (need index.npz + tokens.npy)"
            )
        index = np.load(idx_path, allow_pickle=True)
        self.lengths = index["lengths"]
        self.region_ids = index["region_ids"]
        self.tx_id = [str(t) for t in index["tx_id"]]
        self.hidden_dim = int(index["hidden_dim"])
        self.t_max = int(index["t_max"])
        if in_ram:
            # load the whole token tensor into RAM (avoids slow repeated disk reads)
            self.tokens = np.load(tok_path)
            self.in_ram = True
        else:
            self.tokens = np.load(tok_path, mmap_mode="r")
            self.in_ram = False
        self.tx_to_row = {t: i for i, t in enumerate(self.tx_id)}

    def __len__(self) -> int:
        return len(self.lengths)

    def has(self, tx_id: object) -> bool:
        return str(tx_id) in self.tx_to_row

    def row(self, tx_id: object) -> int:
        return self.tx_to_row[str(tx_id)]


class CachedBERTDataset(TEDataset):
    """Like :class:`TEDataset` but yields precomputed frozen-BERT hidden states.

    Items carry ``bert_hidden`` / ``region_ids`` / ``bert_mask`` instead of
    ``bert_ids``; the encoder uses the cached states and skips the backbone.
    """

    def __init__(
        self,
        df: pd.DataFrame,
        cache: BERTCache,
        cfg,
        vocab: Optional[Dict[str, int]] = None,
        context_mean: Optional[np.ndarray] = None,
        context_std: Optional[np.ndarray] = None,
        feature_set: Optional[str] = None,
        context_ref: Optional[Dict[str, object]] = None,
        condition_vocab: Optional[Dict[str, int]] = None,
        weights: Optional[np.ndarray] = None,
        marker_matrix: Optional[np.ndarray] = None,
    ):
        # vocab is unused when reading cached states, but TEDataset requires one.
        super().__init__(
            df,
            cfg,
            vocab=vocab or {"[UNK]": 1},
            context_mean=context_mean,
            context_std=context_std,
            feature_set=feature_set,
            context_ref=context_ref,
            condition_vocab=condition_vocab,
            weights=weights,
            marker_matrix=marker_matrix,
        )
        self.cache = cache
        self.rows = [cache.row(t) for t in self.df["tx_id"].astype(str)]

    def __getitem__(self, index: int) -> Dict[str, object]:
        row = self.rows[index]
        length = int(self.cache.lengths[row])
        hidden = np.array(self.cache.tokens[row, :length])  # copy out of the memmap
        item: Dict[str, object] = {
            "tx_id": str(self.df.iloc[index].tx_id),
            "context": torch.from_numpy(self.context[index]),
            "label": torch.tensor(self.labels[index], dtype=torch.float32),
            "bert_hidden": torch.from_numpy(hidden),
            "region_ids": torch.from_numpy(self.cache.region_ids[row, :length].astype(np.int64)),
            "bert_mask": torch.ones(length, dtype=torch.float32),
        }
        if self._condition is not None:
            item["condition_id"] = torch.tensor(int(self._condition[index]), dtype=torch.long)
        if self._weights is not None:
            item["weight"] = torch.tensor(float(self._weights[index]), dtype=torch.float32)
        if self.marker_matrix is not None:
            item["marker_feats"] = torch.from_numpy(self.marker_matrix[index])
        return item


def make_cached_collate():
    """Collate cached items: pad ``bert_hidden`` (B, L, H) to the batch max."""

    def collate(batch: List[Dict[str, object]]) -> Dict[str, torch.Tensor]:
        out: Dict[str, object] = {
            "tx_id": [b["tx_id"] for b in batch],
            "context": torch.stack([b["context"] for b in batch]),
            "label": torch.stack([b["label"] for b in batch]),
        }
        max_tok = max(int(b["bert_hidden"].shape[0]) for b in batch)
        hid = int(batch[0]["bert_hidden"].shape[1])
        hidden = torch.zeros(len(batch), max_tok, hid, dtype=batch[0]["bert_hidden"].dtype)
        region_ids = torch.full((len(batch), max_tok), SPECIAL_REGION_ID, dtype=torch.long)
        mask = torch.zeros(len(batch), max_tok)
        for i, b in enumerate(batch):
            length = int(b["bert_hidden"].shape[0])
            hidden[i, :length] = b["bert_hidden"]
            region_ids[i, :length] = b["region_ids"]
            mask[i, :length] = 1.0
        out["bert_hidden"] = hidden
        out["region_ids"] = region_ids
        out["bert_mask"] = mask
        if batch and "condition_id" in batch[0]:
            out["condition_id"] = torch.stack([b["condition_id"] for b in batch])
        if batch and "weight" in batch[0]:
            out["weight"] = torch.stack([b["weight"] for b in batch])
        if batch and "marker_feats" in batch[0]:
            out["marker_feats"] = torch.stack([b["marker_feats"] for b in batch])
        return out

    return collate
