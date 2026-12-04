"""Checkpoint / artifact helpers shared by train, evaluate and predict."""
from __future__ import annotations

import json
import os
from typing import Dict, Optional, Tuple

import numpy as np
import torch

from .config import DotDict, _wrap, to_plain
from .model import PhytoTE

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _resolve_mrnabert_path(path: str) -> str:
    """Find the mRNABERT directory, tolerating a relocated release bundle.

    Checkpoints record the path used at training time (e.g.
    ``../base_models/mRNABERT/models/mRNABERT``).  A downloaded release keeps
    the small tokenizer/config files in ``PhytoTE/models/mRNABERT`` instead.
    """
    candidates = [
        os.environ.get("PHYTOTE_MRNABERT"),
        path,
        os.path.join(PROJECT_ROOT, "models", "mRNABERT"),
        os.path.join(PROJECT_ROOT, "..", "base_models", "mRNABERT", "models", "mRNABERT"),
    ]
    for candidate in candidates:
        if not candidate:
            continue
        candidate = os.path.abspath(os.path.expanduser(str(candidate)))
        if os.path.isfile(os.path.join(candidate, "config.json")):
            return candidate
    return path


def get_tokenizer_vocab(cfg) -> Dict[str, int]:
    """Vocabulary of the mRNABERT tokenizer (token -> id)."""
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        cfg.model.mrnabert.path, trust_remote_code=True
    )
    return tokenizer.get_vocab()


def save_artifacts(output_dir: str, model: PhytoTE, meta: Dict) -> None:
    os.makedirs(output_dir, exist_ok=True)
    torch.save(model.state_dict(), os.path.join(output_dir, "best.pt"))
    with open(os.path.join(output_dir, "meta.json"), "w", encoding="utf-8") as handle:
        json.dump(to_plain(meta), handle, indent=2, ensure_ascii=False)


def load_artifacts(output_dir: str) -> Tuple[DotDict, Dict, Dict]:
    with open(os.path.join(output_dir, "meta.json"), "r", encoding="utf-8") as handle:
        meta = json.load(handle)
    cfg = _wrap(meta["config"])
    mrnabert = cfg.get("model", {}).get("mrnabert")
    if mrnabert is not None:
        mrnabert["path"] = _resolve_mrnabert_path(str(mrnabert.get("path", "")))
        # ``best.pt`` already stores the full backbone; skip loading the large
        # pretrained weights (they would be overwritten by load_state_dict).
        mrnabert["load_pretrained_weights"] = False
    state = torch.load(os.path.join(output_dir, "best.pt"), map_location="cpu")
    return cfg, meta, state


def build_model(cfg) -> PhytoTE:
    return PhytoTE(cfg)


def move_batch(batch: Dict, device: torch.device) -> Dict:
    return {
        key: (value.to(device) if torch.is_tensor(value) else value)
        for key, value in batch.items()
    }


def context_stats_from_meta(meta: Dict) -> Tuple[np.ndarray, np.ndarray]:
    return (
        np.asarray(meta["context_mean"], dtype=np.float32),
        np.asarray(meta["context_std"], dtype=np.float32),
    )


def context_ref_from_meta(meta: Dict) -> Optional[Dict[str, np.ndarray]]:
    """Train-derived reference features stored in ``meta.json``.

    Returns ``None`` for the default context set, ``{}`` when the selected ML
    features need no reference, or ``{'cai_w': ..., 'is_opt': ...}`` otherwise.
    """
    feature_set = meta.get("context_feature_set", "default")
    if feature_set in (None, "default", "v1"):
        return None
    cai_w = meta.get("context_cai_w")
    if cai_w is None:
        return {}
    ref: Dict[str, np.ndarray] = {"cai_w": np.asarray(cai_w, dtype=np.float64)}
    is_opt = meta.get("context_is_opt")
    if is_opt is not None:
        ref["is_opt"] = np.asarray(is_opt, dtype=bool)
    return ref
