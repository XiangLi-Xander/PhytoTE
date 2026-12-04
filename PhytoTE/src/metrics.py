"""Regression metrics implemented with numpy only (no scipy/sklearn)."""
from __future__ import annotations

from typing import Dict

import numpy as np


def pearson(y: np.ndarray, p: np.ndarray) -> float:
    y = np.asarray(y, dtype=np.float64)
    p = np.asarray(p, dtype=np.float64)
    if len(y) < 2:
        return float("nan")
    y = y - y.mean()
    p = p - p.mean()
    denom = np.sqrt((y * y).sum() * (p * p).sum())
    return float((y * p).sum() / denom) if denom > 0 else 0.0


def _rankdata(a: np.ndarray) -> np.ndarray:
    a = np.asarray(a)
    order = np.argsort(a, kind="mergesort")
    ranks = np.empty(len(a), dtype=np.float64)
    sorted_a = a[order]
    i = 0
    while i < len(a):
        j = i
        while j + 1 < len(a) and sorted_a[j + 1] == sorted_a[i]:
            j += 1
        ranks[order[i : j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    return ranks


def spearman(y: np.ndarray, p: np.ndarray) -> float:
    return pearson(_rankdata(y), _rankdata(p))


def r2(y: np.ndarray, p: np.ndarray) -> float:
    y = np.asarray(y, dtype=np.float64)
    p = np.asarray(p, dtype=np.float64)
    ss_res = float(((y - p) ** 2).sum())
    ss_tot = float(((y - y.mean()) ** 2).sum())
    return 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0


def mse(y: np.ndarray, p: np.ndarray) -> float:
    return float(((np.asarray(y, np.float64) - np.asarray(p, np.float64)) ** 2).mean())


def rmse(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.sqrt(mse(y, p)))


def mae(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.abs(np.asarray(y, np.float64) - np.asarray(p, np.float64)).mean())


def regression_metrics(y: np.ndarray, p: np.ndarray) -> Dict[str, float]:
    mask = ~(np.isnan(y) | np.isnan(p))
    y, p = np.asarray(y)[mask], np.asarray(p)[mask]
    return {
        "n": int(len(y)),
        "mse": mse(y, p),
        "rmse": rmse(y, p),
        "mae": mae(y, p),
        "pearson": pearson(y, p),
        "spearman": spearman(y, p),
        "r2": r2(y, p),
    }
