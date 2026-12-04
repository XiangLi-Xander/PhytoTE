"""Run inference with a trained PhytoTE checkpoint.

Input  : TSV with tx_id, 5'UTR/CDS/3'UTR sequences and an abundance column
         (TE is optional and only echoed to the output when present).
Output : TSV with tx_id, predicted_TE and the input abundance.

Example:
    python -m src.predict \
        --output_dir runs/combined_mrnabert \
        --input data/example_te_data.tsv \
        --output runs/combined_mrnabert/predictions.tsv
"""
from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from .data import TEDataset, build_condition_vocab, load_dataframe, make_collate
from .io_utils import (
    context_ref_from_meta,
    context_stats_from_meta,
    get_tokenizer_vocab,
    load_artifacts,
    move_batch,
)
from .model import PhytoTE


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Predict TE with PhytoTE")
    parser.add_argument("--output_dir", required=True, help="Directory with best.pt / meta.json")
    parser.add_argument("--input", required=True, help="Input TSV")
    parser.add_argument("--output", default=None, help="Output TSV (default: <input>.pred.tsv)")
    parser.add_argument("--split", default=None, choices=("train", "valid", "val", "test"),
                        help="Restrict prediction to one split")
    parser.add_argument("--markers", default=None,
                        help="Override the translation-marker table (conditions of the input)")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--device")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg, meta, state = load_artifacts(args.output_dir)
    device = torch.device(
        args.device or cfg.train.device if torch.cuda.is_available() else "cpu"
    )
    output = args.output or os.path.splitext(args.input)[0] + ".pred.tsv"

    df = load_dataframe(args.input, for_training=False)
    condition_vocab = None
    if bool(cfg.model.get("use_condition", False)):
        condition_vocab = build_condition_vocab(df, cfg.data.get("condition_column"))
    if args.split:
        split_col = cfg.data.get("split_column", "split")
        if split_col in df.columns:
            target = "valid" if args.split == "val" else args.split
            want = {target}
            if target == "valid":
                want.add("val")
            df = df[df[split_col].astype(str).str.lower().isin(want)].reset_index(drop=True)
    vocab = get_tokenizer_vocab(cfg)
    mean, std = context_stats_from_meta(meta)

    # Condition-level translation-marker features (if the checkpoint used them).
    marker_matrix = None
    if meta.get("marker_columns"):
        from .markers import MarkerFeatures

        block = cfg.data.get("translation_markers") or {}
        table_path = args.markers or block.get("path")
        if not table_path or not os.path.exists(str(table_path)):
            raise FileNotFoundError(
                "Checkpoint expects translation-marker features but no marker table "
                f"was found (tried {table_path!r}); pass --markers <table.tsv>."
            )
        table = pd.read_csv(str(table_path), sep="\t")
        marker_features = MarkerFeatures.from_meta(meta, table)
        cond_col = cfg.data.get("condition_column", "pair_id")
        if cond_col in df.columns:
            marker_matrix = marker_features.transform(df[cond_col].astype(str))
        else:
            print(f"[predict] warning: no '{cond_col}' column; marker features "
                  f"fall back to the train mean for every row")
            marker_matrix = marker_features.transform([None] * len(df))

    dataset = TEDataset(
        df, cfg, vocab=vocab, context_mean=mean, context_std=std,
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

    preds = []
    with torch.no_grad():
        for batch in loader:
            batch = move_batch(batch, device)
            preds.append(model(batch).float().cpu().numpy())

    result = pd.DataFrame(
        {"tx_id": df["tx_id"].astype(str), "predicted_TE": np.concatenate(preds)}
    )
    if "abundance" in df.columns:
        result["abundance"] = df["abundance"].to_numpy()
    if "TE" in df.columns:
        result["TE"] = df["TE"].to_numpy()
    result.to_csv(output, sep="\t", index=False)
    print(f"[predict] wrote {len(result)} rows to {output}")


if __name__ == "__main__":
    main()
