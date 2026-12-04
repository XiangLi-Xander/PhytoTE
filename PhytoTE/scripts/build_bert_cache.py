#!/usr/bin/env python
"""Pre-compute frozen-mRNABERT token outputs for a dataset (the BERT cache).

The frozen backbone is deterministic, so during the *frozen* training stage its
per-token hidden states need to be computed only once instead of every epoch.
This script writes them to disk in a memory-mappable layout:

    <out-dir>/tokens.npy   float16 (N, T_max, hidden)  -- mmap'd at train time
    <out-dir>/index.npz    lengths, region_ids, tx_id, split, hidden_dim, t_max

``tokens[i, :L]`` holds the mRNABERT last hidden states for row ``i`` (``L =
lengths[i]``), *before* the trainable region embedding. ``region_ids`` and
``lengths`` are stored so the training dataset can slice without re-tokenising.

The cache is a frozen-backbone artefact: it must not be used after unfreezing
(the backbone weights change).

Usage
-----
    python scripts/build_bert_cache.py --config config/combined_mrnabert_v2_autou.yml
    python scripts/build_bert_cache.py --data data/te_combined.tsv --out-dir data/bert_cache
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from src.config import load_config
from src.data import (
    SPECIAL_REGION_ID,
    TEDataset,
    codon_split,
    load_dataframe,
    make_collate,
    take_blocks,
    take_ends,
)
from src.encoders import MRNABERTEncoder
from src.io_utils import get_tokenizer_vocab, move_batch


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default=os.path.join(PROJECT_ROOT, "config", "combined_mrnabert_v2_autou.yml"))
    p.add_argument("--data", default=None, help="default: the config's data.path")
    p.add_argument("--out-dir", default=os.path.join(PROJECT_ROOT, "data", "bert_cache"))
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--device")
    p.add_argument("--limit", type=int, default=0, help="only the first N rows (smoke test)")
    p.add_argument("--no-amp", action="store_true")
    return p.parse_args()


def token_lengths(df, budget) -> np.ndarray:
    """Exact token count produced by ``encode_mrnabert`` for every row."""
    if budget.get("mode", "ends") == "blocks":
        u5 = df["utr5_sequence"].map(
            lambda s: len(take_blocks(s, int(budget.utr5_block))))
        cds = df["cds_sequence"].map(
            lambda s: len(take_blocks(codon_split(s), int(budget.cds_block))))
        u3 = df["utr3_sequence"].map(
            lambda s: len(take_blocks(s, int(budget.utr3_block))))
    else:
        u5 = df["utr5_sequence"].map(lambda s: len(take_ends(s, budget.utr5, 0)))
        cds = df["cds_sequence"].map(lambda s: len(codon_split(s)))
        cds = np.minimum(cds.to_numpy(), budget.cds_start + budget.cds_end)
        u3 = df["utr3_sequence"].map(
            lambda s: len(take_ends(s, budget.utr3_start, budget.utr3_end)))
    return (1 + u5.to_numpy() + 1 + cds + 1 + u3.to_numpy() + 1).astype(np.int32)


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    data_path = args.data or cfg.data.path
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    use_amp = (not args.no_amp) and device.type == "cuda"

    df = load_dataframe(data_path, for_training=True)
    if "tx_id" in df.columns:
        before = len(df)
        df = df.drop_duplicates("tx_id").reset_index(drop=True)
        if len(df) != before:
            print(f"[cache] deduplicated {before} -> {len(df)} rows by tx_id")
    if args.limit:
        df = df.iloc[: args.limit].reset_index(drop=True)
    n = len(df)
    budget = cfg.data.mrnabert_budget

    lengths = token_lengths(df, budget)
    t_max = int(lengths.max())
    print(f"[cache] rows={n} t_max={t_max} device={device} amp={use_amp}")

    os.makedirs(args.out_dir, exist_ok=True)
    tokens_path = os.path.join(args.out_dir, "tokens.npy")

    vocab = get_tokenizer_vocab(cfg)
    ds = TEDataset(df, cfg, vocab=vocab)
    loader = DataLoader(
        ds, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, collate_fn=make_collate(),
    )

    enc = MRNABERTEncoder(
        model_path=cfg.model.mrnabert.path,
        d_model=cfg.model.d_model,
        dropout=float(cfg.model.dropout),
        freeze=True,                       # frozen => deterministic, reusable
        seq_module="none",
    ).to(device).eval()
    hidden = enc.region_embed.embedding_dim

    gb = n * t_max * hidden * 2 / 1e9
    print(f"[cache] allocating {tokens_path} ({gb:.1f} GB)")
    tokens = np.lib.format.open_memmap(tokens_path, mode="w+", dtype=np.float16, shape=(n, t_max, hidden))
    region_ids_all = np.full((n, t_max), SPECIAL_REGION_ID, dtype=np.int8)

    cursor = 0
    t0 = time.time()
    with torch.no_grad():
        for batch in loader:
            mask = batch["bert_mask"]
            rid = batch["region_ids"]
            b = move_batch(batch, device)
            with torch.cuda.amp.autocast(enabled=use_amp):
                h = enc._run_bert(b["bert_ids"], b["bert_mask"])  # (B, T, H), before region_embed
            h = h.float().cpu().numpy()
            bsz = h.shape[0]
            for i in range(bsz):
                length = int(mask[i].sum().item())
                tokens[cursor + i, :length] = h[i, :length].astype(np.float16)
                region_ids_all[cursor + i, :length] = rid[i, :length].numpy().astype(np.int8)
            cursor += bsz
            if cursor % (args.batch_size * 20) == 0 or cursor == n:
                rate = cursor / max(1e-6, time.time() - t0)
                eta = (n - cursor) / max(1e-6, rate)
                print(f"[cache] {cursor}/{n}  ({rate:.0f} rows/s, ETA {eta/60:.1f} min)", flush=True)

    tokens.flush()
    del tokens
    np.savez(
        os.path.join(args.out_dir, "index.npz"),
        lengths=lengths,
        region_ids=region_ids_all,
        tx_id=df["tx_id"].astype(str).to_numpy(),
        hidden_dim=np.int32(hidden),
        t_max=np.int32(t_max),
    )
    print(f"[cache] wrote {args.out_dir}/tokens.npy + index.npz  ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
