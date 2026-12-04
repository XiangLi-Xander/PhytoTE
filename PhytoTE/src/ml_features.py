"""ML-compatible handcrafted features for the PhytoTE context tower.

This module is a faithful port of ``PhytoTE_ML/src/features.py`` so that the
deep model (PhytoTE) can reuse **exactly** the traditional-ML feature
definitions. The context feature set is chosen automatically from the ML
baseline's permutation-importance ranking (see
``scripts/sync_context_features.py``), which writes a small spec file
(``config/context_features.json``). Nothing here is hand-picked.

Reference-dependent features (CAI / optimal / rare codons) are fitted on the
**training split only**, exactly like PhytoTE_ML, so there is no leakage.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

FEATURE_SET_NAME = "ml_top8"
FEATURE_VERSION = 3
DEFAULT_SPEC_PATH = "config/context_features.json"

# --------------------------------------------------------------------------- #
# nucleotide / codon lookup tables
# --------------------------------------------------------------------------- #
BASES = "ACGT"

_BASE_IDX = np.full(256, -1, dtype=np.int16)
for _i, _b in enumerate(BASES.encode()):
    _BASE_IDX[_b] = _i

# Genetic code keyed by RNA codon, translated into A=0,C=1,G=2,T=3 index space
# (index = b0 * 16 + b1 * 4 + b2).
_GENCODE: Dict[str, str] = {}
_b1 = "TTTTTTTTTTTTTTTTCCCCCCCCCCCCCCCCAAAAAAAAAAAAAAAAGGGGGGGGGGGGGGGG"
_b2 = "TTTTCCCCAAAAGGGGTTTTCCCCAAAAGGGGTTTTCCCCAAAAGGGGTTTTCCCCAAAAGGGG"
_b3 = "TCAGTCAGTCAGTCAGTCAGTCAGTCAGTCAGTCAGTCAGTCAGTCAGTCAGTCAGTCAGTCAG"
_AA_STR = "FFLLSSSSYY**CC*WLLLLPPPPHHQQRRRRIIIMTTTTNNKKSSRRVVVVAAAADDEEGGGG"
for _i, (_a, _b, _c, _aa) in enumerate(zip(_b1, _b2, _b3, _AA_STR)):
    _GENCODE[f"{_a}{_b}{_c}"] = _aa

AA_BY_CODON_INDEX = np.empty(64, dtype="<U1")
for _i, _aa in enumerate(_AA_STR):
    _codon = f"{_b1[_i]}{_b2[_i]}{_b3[_i]}"
    _idx = BASES.index(_codon[0]) * 16 + BASES.index(_codon[1]) * 4 + BASES.index(_codon[2])
    AA_BY_CODON_INDEX[_idx] = _aa

AMINO_ACIDS = sorted(set(_AA_STR.replace("*", "")))

_KD: Dict[str, float] = {
    "A": 1.8, "R": -4.5, "N": -3.5, "D": -3.5, "C": 2.5, "Q": -3.5, "E": -3.5,
    "G": -0.4, "H": -3.2, "I": 4.5, "L": 3.8, "K": -3.9, "M": 1.9, "F": 2.8,
    "P": -1.6, "S": -0.8, "T": -0.7, "W": -0.9, "Y": -1.3, "V": 4.2,
}
KD_BY_CODON = np.array([_KD.get(aa, 0.0) for aa in AA_BY_CODON_INDEX], dtype=np.float64)
AROMATIC_BY_CODON = np.array(
    [1.0 if aa in "FYW" else 0.0 for aa in AA_BY_CODON_INDEX], dtype=np.float64
)

FAMILIES: List[List[int]] = []
_fam_by_aa: Dict[str, List[int]] = {}
for _c in range(64):
    _aa = AA_BY_CODON_INDEX[_c]
    if _aa == "*":
        continue
    _fam_by_aa.setdefault(_aa, []).append(_c)
FAMILIES = [fam for fam in _fam_by_aa.values()]
FAMILY_DEGENERACY = np.array([len(f) for f in FAMILIES], dtype=np.int64)

FAMILY_OF_CODON = np.full(64, -1, dtype=np.int64)
for _fid, _fam in enumerate(FAMILIES):
    for _c in _fam:
        FAMILY_OF_CODON[_c] = _fid

_STOP_IDX = [BASES.index(s[0]) * 16 + BASES.index(s[1]) * 4 + BASES.index(s[2])
             for s in ("TAA", "TAG", "TGA")]


def clean_sequence(seq: object) -> str:
    """Same cleaning as PhytoTE: upper-case, DNA alphabet, strip blanks."""
    if seq is None:
        return ""
    if isinstance(seq, float) and np.isnan(seq):
        return ""
    return str(seq).strip().upper().replace("U", "T").replace(" ", "")


REGIONS = ("utr5", "cds", "utr3")
DINUC_ORDER = [a + b for a in BASES for b in BASES]


# --------------------------------------------------------------------------- #
# vectorised per-sequence primitives
# --------------------------------------------------------------------------- #
def _composition_and_dinuc(seq: str) -> Tuple[np.ndarray, np.ndarray, float]:
    if not seq:
        return np.zeros(4, np.float64), np.zeros(16, np.float64), 0.0
    idx = _BASE_IDX[np.frombuffer(seq.encode("ascii", "ignore"), dtype=np.uint8)]
    valid = idx >= 0
    counts = np.bincount(idx[valid], minlength=4).astype(np.float64)
    if len(idx) > 1:
        ok = valid[:-1] & valid[1:]
        d = idx[:-1][ok] * 4 + idx[1:][ok]
        dinuc = np.bincount(d, minlength=16).astype(np.float64)
    else:
        dinuc = np.zeros(16, np.float64)
    invalid = 1.0 - valid.mean() if len(idx) else 0.0
    return counts, dinuc, invalid


def _codon_counts(seq: str) -> Tuple[np.ndarray, np.ndarray, float]:
    empty = np.zeros(64, np.float64), np.zeros(3, np.float64), 0.0
    if len(seq) < 3:
        return empty
    n_cod = len(seq) // 3
    idx = _BASE_IDX[np.frombuffer(seq.encode("ascii", "ignore"), dtype=np.uint8)][: n_cod * 3]
    idx = idx.reshape(-1, 3)
    ok = (idx >= 0).all(axis=1)
    sub = idx[ok]
    if len(sub) == 0:
        return np.zeros(64, np.float64), np.zeros(3, np.float64), 1.0
    cod = sub[:, 0] * 16 + sub[:, 1] * 4 + sub[:, 2]
    counts = np.bincount(cod, minlength=64).astype(np.float64)
    gc_pos = ((sub == 1) | (sub == 2)).mean(axis=0)
    invalid = 1.0 - ok.mean()
    return counts, gc_pos, invalid


def effective_number_of_codons(codon_counts: np.ndarray) -> float:
    fs = []
    for k in (2, 3, 4, 6):
        vals = []
        for fid in np.nonzero(FAMILY_DEGENERACY == k)[0]:
            cols = FAMILIES[fid]
            n = codon_counts[cols].sum()
            if n <= 1:
                continue
            p2 = float((codon_counts[cols] ** 2).sum()) / (n * n)
            vals.append((n * p2 - 1.0) / (n - 1.0))
        fs.append(np.mean(vals) if vals else 1.0)
    f2, f3, f4, f6 = (max(f, 1e-9) for f in fs)
    enc = 2.0 + 9.0 / f2 + 1.0 / f3 + 5.0 / f4 + 3.0 / f6
    return float(np.clip(enc, 20.0, 61.0))


# --------------------------------------------------------------------------- #
# reference-dependent features (CAI / optimal codons)
# --------------------------------------------------------------------------- #
def cai_reference_from_counts(codon_counts: np.ndarray) -> np.ndarray:
    w = np.zeros(64, dtype=np.float64)
    total = codon_counts.sum(axis=0).astype(np.float64)
    for fam in FAMILIES:
        fam_counts = total[fam]
        denom = fam_counts.max() if len(fam_counts) else 0.0
        if denom <= 0:
            continue
        for c in fam:
            w[c] = total[c] / denom
    return w


def optimal_codons_from_counts(codon_counts: np.ndarray) -> np.ndarray:
    is_opt = np.zeros(64, dtype=bool)
    total = codon_counts.sum(axis=0).astype(np.float64)
    for fam in FAMILIES:
        fam_counts = total[fam]
        is_opt[fam[int(np.argmax(fam_counts))]] = True
    return is_opt


def reference_features(
    codon_counts: np.ndarray, cai_w: np.ndarray, is_opt: np.ndarray
) -> Tuple[np.ndarray, List[str]]:
    n = codon_counts.shape[0]
    logw = np.where(cai_w > 0, np.log(np.where(cai_w > 0, cai_w, 1.0)), 0.0)
    valid = (codon_counts > 0) & (cai_w > 0)[None, :]
    product = np.where(valid, codon_counts * logw[None, :], 0.0)
    denom = np.where(valid, codon_counts, 0.0).sum(axis=1)
    cai = np.where(denom > 0, np.exp(product.sum(axis=1) / np.maximum(denom, 1.0)), np.nan)

    n_codons = codon_counts.sum(axis=1)
    frac_opt = np.where(
        n_codons > 0,
        (codon_counts * is_opt[None, :]).sum(axis=1) / np.maximum(n_codons, 1.0),
        np.nan,
    )
    rare = (cai_w > 0) & (cai_w < 0.2)
    frac_rare = np.where(
        n_codons > 0,
        (codon_counts * rare[None, :]).sum(axis=1) / np.maximum(n_codons, 1.0),
        np.nan,
    )
    X = np.column_stack([cai, frac_opt, frac_rare]).astype(np.float32)
    return X, ["cai", "frac_optimal_codons", "frac_rare_codons"]


REFERENCE_FEATURE_NAMES = ["cai", "frac_optimal_codons", "frac_rare_codons"]


# --------------------------------------------------------------------------- #
# full extractor
# --------------------------------------------------------------------------- #
@dataclass
class BaseFeatures:
    X: np.ndarray
    names: List[str]
    codon_counts: np.ndarray
    aa_counts: np.ndarray = field(default_factory=lambda: np.zeros((0, 0)))


def _kozak_onehot(seq: str, offset: int) -> np.ndarray:
    out = np.zeros(4, dtype=np.float32)
    if not seq or len(seq) < abs(offset):
        return out
    ch = seq[offset]
    j = BASES.find(ch)
    if j >= 0:
        out[j] = 1.0
    return out


def extract_base(sequences: Dict[str, Sequence[str]], abundance: np.ndarray) -> BaseFeatures:
    """Build the reference-free feature matrix (all base features)."""
    u5 = [clean_sequence(s) for s in sequences["utr5"]]
    cds = [clean_sequence(s) for s in sequences["cds"]]
    u3 = [clean_sequence(s) for s in sequences["utr3"]]
    n = len(abundance)

    comp = {r: np.zeros((n, 4), np.float64) for r in REGIONS}
    dinuc = {r: np.zeros((n, 16), np.float64) for r in REGIONS}
    invalid = {r: np.zeros(n, np.float64) for r in REGIONS}
    lengths = {r: np.zeros(n, np.float64) for r in REGIONS}
    codon_counts = np.zeros((n, 64), np.float64)
    gc_pos = np.zeros((n, 3), np.float64)
    cds_invalid = np.zeros(n, np.float64)

    kozak_m3 = np.zeros((n, 4), np.float32)
    kozak_p4 = np.zeros((n, 4), np.float32)
    uorf = np.zeros(n, np.float64)
    atg_density = np.zeros(n, np.float64)
    polya = np.zeros(n, np.float64)
    are = np.zeros(n, np.float64)
    pyrimidine_end = np.zeros(n, np.float64)

    for i in range(n):
        for reg, seq in (("utr5", u5[i]), ("cds", cds[i]), ("utr3", u3[i])):
            c, d, inv = _composition_and_dinuc(seq)
            comp[reg][i] = c
            dinuc[reg][i] = d
            invalid[reg][i] = inv
            lengths[reg][i] = len(seq)
        cc, gp, cinv = _codon_counts(cds[i])
        codon_counts[i] = cc
        gc_pos[i] = gp
        cds_invalid[i] = cinv

        kozak_m3[i] = _kozak_onehot(u5[i], -3)
        kozak_p4[i] = _kozak_onehot(cds[i], 3)
        uorf[i] = u5[i].count("ATG")
        atg_density[i] = uorf[i] / max(len(u5[i]), 1)
        polya[i] = u3[i].count("AATAAA")
        are[i] = u3[i].count("ATTTA")
        tail = u5[i][-20:]
        if tail:
            pyrimidine_end[i] = sum(1 for ch in tail if ch in "CT") / len(tail)

    names: List[str] = []
    blocks: List[np.ndarray] = []

    def add(name: str, col: np.ndarray) -> None:
        names.append(name)
        blocks.append(np.asarray(col, dtype=np.float32).reshape(n, 1))

    abundance = np.asarray(abundance, dtype=np.float64)
    add("abundance", abundance)
    add("log_abundance", np.log1p(np.maximum(abundance, 0.0)))
    tx_len = lengths["utr5"] + lengths["cds"] + lengths["utr3"]
    add("log_utr5_len", np.log1p(lengths["utr5"]))
    add("log_cds_len", np.log1p(lengths["cds"]))
    add("log_utr3_len", np.log1p(lengths["utr3"]))
    add("log_tx_len", np.log1p(tx_len))
    add("cds_codon_count", lengths["cds"] / 3.0)
    add("utr5_frac", lengths["utr5"] / np.maximum(tx_len, 1.0))
    add("cds_frac", lengths["cds"] / np.maximum(tx_len, 1.0))
    add("utr3_frac", lengths["utr3"] / np.maximum(tx_len, 1.0))

    for reg in REGIONS:
        tot = np.maximum(comp[reg].sum(axis=1), 1.0)
        add(f"{reg}_gc", (comp[reg][:, 1] + comp[reg][:, 2]) / tot)
        for j, base in enumerate(BASES):
            add(f"{reg}_frac_{base}", comp[reg][:, j] / tot)
        dtot = np.maximum(dinuc[reg].sum(axis=1), 1.0)
        for j, dn in enumerate(DINUC_ORDER):
            add(f"{reg}_di_{dn}", dinuc[reg][:, j] / dtot)
        add(f"{reg}_ambiguous_frac", invalid[reg])

    for j, pos in enumerate(("1", "2", "3")):
        add(f"cds_gc{pos}", gc_pos[:, j])
    aa_counts = np.zeros((n, len(AMINO_ACIDS)), np.float64)
    for j, aa in enumerate(AMINO_ACIDS):
        cols = [c for c in range(64) if AA_BY_CODON_INDEX[c] == aa]
        aa_counts[:, j] = codon_counts[:, cols].sum(axis=1)
    aa_tot = np.maximum(aa_counts.sum(axis=1), 1.0)
    for j, aa in enumerate(AMINO_ACIDS):
        add(f"cds_aa_{aa}", aa_counts[:, j] / aa_tot)

    n_cod = np.maximum(codon_counts.sum(axis=1), 1.0)
    gravy = (codon_counts * KD_BY_CODON[None, :]).sum(axis=1) / n_cod
    aromatic = (codon_counts * AROMATIC_BY_CODON[None, :]).sum(axis=1) / n_cod
    add("cds_gravy", gravy)
    add("cds_aromaticity", aromatic)
    enc = np.array([effective_number_of_codons(codon_counts[i]) for i in range(n)])
    add("cds_enc", enc)
    add("cds_ambiguous_codon_frac", cds_invalid)
    for k, sidx in enumerate(_STOP_IDX):
        add(f"cds_stop_{('TAA', 'TAG', 'TGA')[k]}", (codon_counts[:, sidx] > 0).astype(np.float32))

    add("utr5_uorf_count", uorf)
    add("utr5_atg_density", atg_density)
    add("utr5_pyrimidine_tail", pyrimidine_end)
    for j, base in enumerate(BASES):
        add(f"utr5_kozak_m3_{base}", kozak_m3[:, j])
    for j, base in enumerate(BASES):
        add(f"cds_kozak_p4_{base}", kozak_p4[:, j])
    add("utr3_polya_count", polya)
    add("utr3_are_count", are)

    X = np.concatenate(blocks, axis=1).astype(np.float32)
    return BaseFeatures(X=X, names=names, codon_counts=codon_counts.astype(np.float32),
                        aa_counts=aa_counts.astype(np.float32))


BASE_FEATURE_NAMES: List[str] = []
ALL_FEATURE_NAMES: List[str] = []


def _ensure_feature_names() -> None:
    """Populate the catalogue of every ML feature name without touching data."""
    global BASE_FEATURE_NAMES, ALL_FEATURE_NAMES
    if ALL_FEATURE_NAMES:
        return
    one = {"utr5": [""], "cds": [""], "utr3": [""]}
    names = extract_base(one, np.zeros(1)).names
    BASE_FEATURE_NAMES = list(names)
    ALL_FEATURE_NAMES = BASE_FEATURE_NAMES + list(REFERENCE_FEATURE_NAMES)


def all_feature_names() -> List[str]:
    _ensure_feature_names()
    return list(ALL_FEATURE_NAMES)


# --------------------------------------------------------------------------- #
# spec file (auto-generated by scripts/sync_context_features.py)
# --------------------------------------------------------------------------- #
def load_spec(spec_path: Optional[str] = None) -> Dict[str, object]:
    path = spec_path or DEFAULT_SPEC_PATH
    if not os.path.isabs(path):
        path = os.path.join(os.getcwd(), path)
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Context feature spec not found: {path}. "
            "Run `python scripts/sync_context_features.py` first."
        )
    with open(path, "r", encoding="utf-8") as fh:
        spec = json.load(fh)
    if "features" not in spec or not spec["features"]:
        raise ValueError(f"Spec {path} has no 'features' list")
    return spec


def save_spec(features: Sequence[str], spec_path: Optional[str] = None, **extra) -> str:
    path = spec_path or DEFAULT_SPEC_PATH
    payload = {
        "feature_set": FEATURE_SET_NAME,
        "feature_version": FEATURE_VERSION,
        "features": list(features),
    }
    payload.update(extra)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, ensure_ascii=False)
    return path


# --------------------------------------------------------------------------- #
# matrix construction / selection
# --------------------------------------------------------------------------- #
def _df_sequences(df: pd.DataFrame) -> Dict[str, Sequence[str]]:
    return {r: df[f"{r}_sequence"].tolist() for r in REGIONS}


def make_reference(df: pd.DataFrame) -> Dict[str, object]:
    """Fit the CAI / optimal-codon reference on ``df`` (TRAIN split only)."""
    seqs = _df_sequences(df)
    abundance = pd.to_numeric(df["abundance"], errors="coerce").fillna(0.0).to_numpy()
    base = extract_base(seqs, abundance)
    return {
        "cai_w": cai_reference_from_counts(base.codon_counts).tolist(),
        "is_opt": optimal_codons_from_counts(base.codon_counts).astype(int).tolist(),
    }


def build_full_matrix(
    df: pd.DataFrame, ref: Optional[Dict[str, object]] = None
) -> Tuple[np.ndarray, List[str]]:
    """Full (n, F) ML feature matrix + names (reference features appended)."""
    seqs = _df_sequences(df)
    abundance = pd.to_numeric(df["abundance"], errors="coerce").fillna(0.0).to_numpy()
    base = extract_base(seqs, abundance)
    X, names = base.X, list(base.names)
    if ref is not None and ref.get("cai_w") is not None:
        cai_w = np.asarray(ref["cai_w"], dtype=np.float64)
        is_opt = np.asarray(ref.get("is_opt"), dtype=bool) if ref.get("is_opt") is not None else np.zeros(64, bool)
        R, rn = reference_features(base.codon_counts, cai_w, is_opt)
        X = np.concatenate([X, R], axis=1)
        names = names + rn
    return X.astype(np.float32), names


def select_columns(X: np.ndarray, names: List[str], selected: Sequence[str]) -> np.ndarray:
    """Select ``selected`` columns (by name) preserving the requested order."""
    missing = [f for f in selected if f not in names]
    if missing:
        raise KeyError(
            f"Requested context features not produced by the extractor: {missing}. "
            f"Available: {sorted(names)}"
        )
    idx = [names.index(f) for f in selected]
    return np.nan_to_num(X[:, idx], nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def compute_context_matrix(
    df: pd.DataFrame,
    features: Sequence[str],
    ref: Optional[Dict[str, object]] = None,
) -> np.ndarray:
    X, names = build_full_matrix(df, ref=ref)
    return select_columns(X, names, features)
