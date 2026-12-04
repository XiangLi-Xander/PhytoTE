"""Cell-wise inference with a trained PhytoTE checkpoint (plan A)."""
from __future__ import annotations

import os
import sys
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

PHYTO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PHYTO_ROOT not in sys.path:
    sys.path.insert(0, PHYTO_ROOT)

from src.data import TEDataset, make_collate  # noqa: E402
from src.io_utils import (  # noqa: E402
    context_ref_from_meta,
    context_stats_from_meta,
    get_tokenizer_vocab,
    load_artifacts,
    move_batch,
)
from src.markers import MarkerFeatures  # noqa: E402
from src.model import PhytoTE  # noqa: E402


def resolve_device(arg: Optional[str]) -> torch.device:
    if arg:
        return torch.device(arg)
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def build_model(output_dir: str, device: torch.device):
    cfg, meta, state = load_artifacts(output_dir)
    model = PhytoTE(cfg).to(device)
    model.load_state_dict(state)
    model.eval()
    return cfg, meta, model


def marker_matrix_for(cfg, meta, df: pd.DataFrame,
                      markers_path: Optional[str]) -> Optional[np.ndarray]:
    if not meta.get("marker_columns"):
        return None
    block = cfg.data.get("translation_markers") or {}
    table_path = markers_path or block.get("path")
    if not table_path or not os.path.exists(str(table_path)):
        raise FileNotFoundError(
            "checkpoint expects translation-marker features; pass --markers <table.tsv>"
        )
    table = pd.read_csv(str(table_path), sep="\t")
    features = MarkerFeatures.from_meta(meta, table)
    cond_col = cfg.data.get("condition_column", "pair_id")
    if cond_col in df.columns:
        return features.transform(df[cond_col].astype(str))
    print(f"[predict] warning: no '{cond_col}' column; marker features use the train mean")
    return features.transform([None] * len(df))


@torch.no_grad()
def predict_cells(
    df: pd.DataFrame,
    output_dir: str,
    device: torch.device,
    batch_size: int = 64,
    markers_path: Optional[str] = None,
    num_workers: int = 0,
) -> np.ndarray:
    """Predict one TE per row of ``df`` (needs tx_id/sequences/abundance/pair_id)."""
    cfg, meta, model = build_model(output_dir, device)
    vocab = get_tokenizer_vocab(cfg)
    mean, std = context_stats_from_meta(meta)
    marker_matrix = marker_matrix_for(cfg, meta, df, markers_path)

    dataset = TEDataset(
        df, cfg, vocab=vocab, context_mean=mean, context_std=std,
        context_ref=context_ref_from_meta(meta), marker_matrix=marker_matrix,
    )
    loader = DataLoader(
        dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers,
        collate_fn=make_collate(),
    )
    preds = []
    for batch in loader:
        batch = move_batch(batch, device)
        preds.append(model(batch).float().cpu().numpy())
    return np.concatenate(preds) if preds else np.zeros(0, dtype=np.float32)
