"""Evaluate a trained PhytoTE checkpoint on a held-out split.

Example:
    python -m src.evaluate --output_dir runs/combined_mrnabert --split test
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from .data import TEDataset, assign_splits, build_condition_vocab, load_dataframe, make_collate
from .io_utils import (
    context_ref_from_meta,
    context_stats_from_meta,
    get_tokenizer_vocab,
    load_artifacts,
    move_batch,
)
from .metrics import regression_metrics
from .model import PhytoTE


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate PhytoTE")
    parser.add_argument("--output_dir", required=True, help="Directory with best.pt / meta.json")
    parser.add_argument("--split", default="test", choices=("train", "valid", "test"))
    parser.add_argument("--data", help="Override the data path stored in meta.json")
    parser.add_argument("--markers", help="Override the translation-marker table")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--device")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg, meta, state = load_artifacts(args.output_dir)
    if args.data:
        cfg.data.path = args.data
    device = torch.device(
        args.device or cfg.train.device if torch.cuda.is_available() else "cpu"
    )

    df = assign_splits(load_dataframe(cfg.data.path, for_training=True), cfg, cfg.seed)
    split_df = df[df[cfg.data.split_column] == args.split].reset_index(drop=True)
    if len(split_df) == 0:
        raise SystemExit(f"Split '{args.split}' is empty")

    vocab = get_tokenizer_vocab(cfg)
    mean, std = context_stats_from_meta(meta)
    condition_vocab = None
    if bool(cfg.model.get("use_condition", False)):
        condition_vocab = build_condition_vocab(df, cfg.data.get("condition_column"))

    marker_matrix = None
    if meta.get("marker_columns"):
        from .markers import MarkerFeatures
        block = cfg.data.get("translation_markers") or {}
        table_path = args.markers or block.get("path")
        if not table_path or not os.path.exists(str(table_path)):
            raise FileNotFoundError(
                "Checkpoint expects translation-marker features; pass --markers <table.tsv>"
            )
        marker_features = MarkerFeatures.from_meta(
            meta, pd.read_csv(str(table_path), sep="\t"))
        cond_col = cfg.data.get("condition_column", "pair_id")
        if cond_col in split_df.columns:
            marker_matrix = marker_features.transform(split_df[cond_col].astype(str))
        else:
            marker_matrix = marker_features.transform([None] * len(split_df))

    dataset = TEDataset(
        split_df, cfg, vocab=vocab, context_mean=mean, context_std=std,
        context_ref=context_ref_from_meta(meta), condition_vocab=condition_vocab,
        marker_matrix=marker_matrix,
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=make_collate(),
    )

    model = PhytoTE(cfg).to(device)
    model.load_state_dict(state)
    model.eval()

    targets, preds = [], []
    with torch.no_grad():
        for batch in loader:
            batch = move_batch(batch, device)
            preds.append(model(batch).float().cpu().numpy())
            targets.append(batch["label"].float().cpu().numpy())
    metrics = regression_metrics(np.concatenate(targets), np.concatenate(preds))
    print(f"[eval:{args.split}] {metrics}")

    out_path = os.path.join(args.output_dir, f"metrics_{args.split}.json")
    with open(out_path, "w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2)
    print(f"[eval] wrote {out_path}")


if __name__ == "__main__":
    main()
