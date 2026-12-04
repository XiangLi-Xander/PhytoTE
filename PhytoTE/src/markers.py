"""Condition-level translation-marker features.

A marker table is a TSV with one row per **condition** (``pair_id``) collecting
the RNA-seq TPM of a small, conserved panel of translation-related genes (the
"star genes"; see ``data/translation_panel/``). Because each marker value is
constant within a condition, these features describe the *translational state*
of the sample rather than of a single transcript, and -- unlike a learned
condition embedding -- they are available for conditions never seen in training.

Pipeline: ``log1p`` -> per-marker z-score (train statistics) -> PCA -> the
``n_components`` scores are concatenated with the sequence/context towers.

All statistics (means, std, PCA loadings) are fitted on the **train split only**
and persisted in ``meta.json`` so inference reproduces them exactly.
"""
from __future__ import annotations

import os
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

try:  # sklearn is already a project dependency (ML features); keep import lazy-safe
    from sklearn.decomposition import PCA
except Exception:  # pragma: no cover
    PCA = None


class MarkerFeatures:
    """Join a condition -> marker-TPM table and reduce it to PCA scores."""

    def __init__(
        self,
        table: pd.DataFrame,
        markers: Sequence[str],
        key: str = "pair_id",
        n_components: int = 8,
        standardize: bool = True,
        min_coverage: float = 0.5,
    ):
        self.key = key
        self.n_components = int(n_components)
        self.standardize = bool(standardize)
        self.min_coverage = float(min_coverage)

        table = table.copy()
        # Drop markers that are missing for too large a fraction of conditions.
        present = [
            m for m in markers
            if m in table.columns and table[m].notna().mean() >= self.min_coverage
        ]
        if not present:
            raise ValueError(
                "No marker column passed the coverage filter; check the marker table."
            )
        dropped = [m for m in markers if m not in present]
        if dropped:
            print(f"[markers] dropping {len(dropped)} low-coverage markers: "
                  f"{dropped[:8]}{' ...' if len(dropped) > 8 else ''}")
        self.markers: List[str] = list(present)

        idx = table.set_index(key)
        self._raw = idx[self.markers].apply(pd.to_numeric, errors="coerce").astype(np.float64)

        # fitted attributes
        self.mean_: Optional[np.ndarray] = None
        self.std_: Optional[np.ndarray] = None
        self.pca_mean_: Optional[np.ndarray] = None
        self.components_: Optional[np.ndarray] = None
        self.available_conditions_: set = set()
        self.n_missing_conditions_ = 0

    # ------------------------------------------------------------------ #
    # fitting / transforming
    # ------------------------------------------------------------------ #
    def _raw_matrix(self, conditions: Sequence[object]) -> np.ndarray:
        """(N, n_markers) log1p TPM; unknown conditions stay NaN."""
        conds = self._raw.index
        lookup = {c: i for i, c in enumerate(conds)}
        values = self._raw.to_numpy(dtype=np.float64)
        out = np.full((len(conditions), len(self.markers)), np.nan, dtype=np.float64)
        n_missing = 0
        for i, c in enumerate(conditions):
            j = lookup.get(str(c))
            if j is None:
                n_missing += 1
                continue
            out[i] = values[j]
        self.n_missing_conditions_ = n_missing
        return np.log1p(np.clip(out, a_min=0.0, a_max=None))

    def fit(self, conditions: Sequence[object]) -> "MarkerFeatures":
        X = self._raw_matrix(conditions)
        if X.size == 0:
            raise ValueError("Cannot fit marker features on an empty condition list.")
        self.mean_ = np.nanmean(X, axis=0)
        self.mean_ = np.where(np.isfinite(self.mean_), self.mean_, 0.0)
        if self.standardize:
            std = np.nanstd(X, axis=0)
            std = np.where(np.isfinite(std) & (std > 1e-8), std, 1.0)
        else:
            std = np.ones(X.shape[1], dtype=np.float64)
        self.std_ = std

        Z = self._standardize(X)
        k = max(1, min(self.n_components, Z.shape[1], max(1, Z.shape[0] - 1)))
        self.n_components = int(k)
        if PCA is None:  # fallback: identity projection (no reduction)
            self.pca_mean_ = Z.mean(axis=0)
            self.components_ = np.eye(Z.shape[1])
            self.n_components = Z.shape[1]
        else:
            pca = PCA(n_components=k, svd_solver="full")
            pca.fit(Z)
            self.pca_mean_ = pca.mean_.astype(np.float64)
            self.components_ = pca.components_.astype(np.float64)
        self.available_conditions_ = set(map(str, conditions))
        return self

    def _standardize(self, X: np.ndarray) -> np.ndarray:
        Z = (X - self.mean_) / self.std_
        return np.nan_to_num(Z, nan=0.0, posinf=0.0, neginf=0.0)

    def transform(self, conditions: Sequence[object]) -> np.ndarray:
        if self.components_ is None:
            raise RuntimeError("MarkerFeatures.fit must be called before transform.")
        X = self._raw_matrix(conditions)
        Z = self._standardize(X)
        return ((Z - self.pca_mean_) @ self.components_.T).astype(np.float32)

    # ------------------------------------------------------------------ #
    # persistence
    # ------------------------------------------------------------------ #
    def to_meta(self) -> Dict[str, object]:
        return {
            "marker_columns": list(self.markers),
            "marker_components": self.n_components,
            "marker_standardize": self.standardize,
            "marker_mean": None if self.mean_ is None else self.mean_.tolist(),
            "marker_std": None if self.std_ is None else self.std_.tolist(),
            "marker_pca_mean": None if self.pca_mean_ is None else self.pca_mean_.tolist(),
            "marker_pca_components": (
                None if self.components_ is None else self.components_.tolist()
            ),
            "marker_key": self.key,
        }

    @classmethod
    def from_meta(cls, meta: Dict[str, object], table: pd.DataFrame) -> "MarkerFeatures":
        markers = list(meta["marker_columns"])
        key = str(meta.get("marker_key", "pair_id"))
        missing = [m for m in markers if m not in table.columns]
        if missing:
            raise ValueError(
                f"marker table lacks {len(missing)} columns required by the "
                f"checkpoint: {missing[:8]}{' ...' if len(missing) > 8 else ''}"
            )
        obj = cls(
            table, markers, key=key,
            n_components=int(meta.get("marker_components", len(markers))),
            standardize=bool(meta.get("marker_standardize", True)),
            min_coverage=0.0,
        )
        obj.mean_ = np.asarray(meta["marker_mean"], dtype=np.float64)
        obj.std_ = np.asarray(meta["marker_std"], dtype=np.float64)
        obj.pca_mean_ = np.asarray(meta["marker_pca_mean"], dtype=np.float64)
        obj.components_ = np.asarray(meta["marker_pca_components"], dtype=np.float64)
        obj.n_components = int(meta.get("marker_components", obj.components_.shape[0]))
        return obj


# ---------------------------------------------------------------------- #
# config helpers
# ---------------------------------------------------------------------- #
def marker_config(cfg) -> Optional[Dict[str, object]]:
    if not bool(cfg.model.get("use_markers", False)):
        return None
    block = cfg.data.get("translation_markers")
    if not block:
        raise ValueError(
            "model.use_markers=true requires data.translation_markers{path: ...}"
        )
    return block


def load_marker_features(cfg) -> Optional[MarkerFeatures]:
    """Build (unfitted) marker features from the config-provided table."""
    block = marker_config(cfg)
    if block is None:
        return None
    path = str(block.get("path"))
    path = os.path.expanduser(path)
    if not os.path.exists(path):
        raise FileNotFoundError(f"translation marker table not found: {path}")
    table = pd.read_csv(path, sep="\t")
    if str(block.get("key", "pair_id")) not in table.columns:
        raise ValueError(f"marker table {path} lacks key column '{block.get('key', 'pair_id')}'")
    markers = block.get("markers")
    explicit = markers is not None
    if markers is None:
        key = str(block.get("key", "pair_id"))
        markers = [c for c in table.columns if c not in (key, "species", "condition")]
    # An explicit marker list (e.g. the all-species ortholog intersection) is
    # honoured as-is: no coverage-based dropping, only missing columns error out.
    min_coverage = float(block.get("min_coverage", 0.5))
    if explicit:
        min_coverage = 0.0
        missing_cols = [m for m in markers if m not in table.columns]
        if missing_cols:
            raise ValueError(f"marker table {path} is missing selected markers: {missing_cols}")
    return MarkerFeatures(
        table,
        markers,
        key=str(block.get("key", "pair_id")),
        n_components=int(block.get("n_components", 8)),
        standardize=bool(block.get("standardize", True)),
        min_coverage=min_coverage,
    )
