#!/usr/bin/env python
"""Region-position shuffling with equal-length windows (default 30 nt).

Motivation
----------
The original ``region_partition_scan.py`` shuffled the whole front/middle/back
third of each region.  CDS thirds are ~360 nt while 5'UTR/3'UTR thirds are only
~30 nt, so the absolute |dTE| was dominated by the number of shuffled bases.
In addition, only the model-visible part of a region can affect the prediction:
5'UTR first 150 nt, CDS first 220 + last 60 codons, 3'UTR first 40 + last 40 nt.

This script fixes both issues:

* every perturbation is a **30-nt window** (10 codons for CDS, frame preserved);
* windows are placed at the 5' end, centre and 3' end of the **model-visible**
  region, so no window is silently truncated;
* the 3'UTR middle is omitted because it lies outside the model window for
  almost all genes (the model only reads the first and last 40 nt).

Definitions
-----------
5'UTR (length >= 30 nt):
    front  = [0, 30)
    middle = centred 30-nt window
    back   = [L-30, L)

CDS (model-visible codons = first 220 + last 60, or all if shorter):
    front  = model-visible codons 1..10   (codon 0/ATG is protected)
    middle = 10 codons centred on the model-visible CDS
    back   = last 10 model-visible codons (3' end)

3'UTR (length >= 60 nt; only model-visible blocks):
    front  = first 30 nt after the stop codon (within the first 40 nt)
    back   = last 30 nt (within the last 40 nt)
    (middle is not modelled for long 3'UTRs and is therefore not reported)

Every window is shuffled 3 times independently.  Context (length/GC/abundance)
is frozen to the reference values, so only the sequence tower changes.

Usage
-----
    python scripts/region_partition_equal_window.py \
        --gene-list runs/analysis_genes_50.tsv \
        --out-dir runs/region_partition_30nt \
        --device cuda

Outputs
-------
    <out-dir>/region_partition_raw.tsv
    <out-dir>/summary/partition_summary.tsv
    <out-dir>/summary/partition_by_gene.tsv
    <out-dir>/README.md
"""
from __future__ import annotations

import argparse
import os
import random
import sys
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)

from seq_attribution import (  # noqa: E402
    STOP_CODONS,
    block_budget,
    Scorer,
    clean,
    load_genes,
    modeled_codon_indices,
    modeled_utr_ranges,
    split_codons,
    utr_block,
)

PARTS = ("front", "middle", "back")


# --------------------------------------------------------------------------- #
# window definitions
# --------------------------------------------------------------------------- #
def windows_5utr(length: int, w: int) -> Dict[str, Tuple[int, int]]:
    if length < w:
        return {}
    mid = (length - w) // 2
    return {"front": (0, w), "middle": (mid, mid + w), "back": (length - w, length)}


def windows_cds(codons: Sequence[str], budget, n_codons: int) -> Dict[str, List[int]]:
    """Return codon-index lists for 10-codon windows (30 nt)."""
    modelled = modeled_codon_indices(len(codons), budget)
    if len(modelled) < n_codons + 1:
        return {}
    out: Dict[str, List[int]] = {}
    # front: skip codon 0 (ATG)
    out["front"] = list(modelled[1 : 1 + n_codons])
    mid = len(modelled) // 2 - n_codons // 2
    out["middle"] = list(modelled[mid : mid + n_codons])
    out["back"] = list(modelled[-n_codons:])
    return {k: v for k, v in out.items() if len(v) == n_codons}


def windows_3utr(length: int, budget, w: int) -> Dict[str, Tuple[int, int]]:
    """Windows inside the model-visible 3'UTR blocks (front/middle/back)."""
    min_len = (w + 3) if block_budget(budget) else max(w, 60)
    if length < min_len:
        return {}
    ranges = modeled_utr_ranges(length, int(budget.utr3_start), int(budget.utr3_end),
                                block=utr_block(budget, "utr3"))
    if not ranges:
        return {}
    out: Dict[str, Tuple[int, int]] = {}

    # front: first window after the stop codon (stop codon occupies 0..2)
    a, b = ranges[0]
    s = max(a, 3)
    e = min(b, s + w)
    if e - s == w:
        out["front"] = (s, e)

    # middle: centred inside the middle modelled block (or the whole region
    # when it is short enough that the model reads all of it)
    if len(ranges) >= 3:
        a, b = ranges[1]
        if b - a >= w:
            s = a + (b - a - w) // 2
            out["middle"] = (s, s + w)
    elif len(ranges) == 1 and ranges[0][1] - ranges[0][0] >= w:
        s = (length - w) // 2
        out["middle"] = (s, s + w)

    # back: last window of the last modelled block
    a, b = ranges[-1]
    s = max(a, b - w)
    e = b
    if e - s == w:
        out["back"] = (s, e)

    return out


# --------------------------------------------------------------------------- #
# shuffling
# --------------------------------------------------------------------------- #
def shuffle_nt(seq: str, start: int, end: int, rng: random.Random) -> str:
    chars = list(seq)
    sub = chars[start:end]
    rng.shuffle(sub)
    chars[start:end] = sub
    return "".join(chars)


def shuffle_codons(codons: List[str], indices: Sequence[int],
                   rng: random.Random) -> Tuple[List[str], int]:
    """Shuffle only the selected codons; stop codons stay in place."""
    out = list(codons)
    movable = [i for i in indices if out[i] not in STOP_CODONS]
    vals = [out[i] for i in movable]
    rng.shuffle(vals)
    for i, v in zip(movable, vals):
        out[i] = v
    return out, 3 * len(movable)


# --------------------------------------------------------------------------- #
# main analysis
# --------------------------------------------------------------------------- #
def build_rows(genes: pd.DataFrame, budget, pair_id: str, reps: int,
               seed: int, w_nt: int, w_cod: int) -> pd.DataFrame:
    rows: List[dict] = []
    for i, row in genes.iterrows():
        gene = str(row.gene)
        u5 = clean(row.utr5_sequence)
        cds = clean(row.cds_sequence)
        u3 = clean(row.utr3_sequence)
        codons = split_codons(cds)

        wins5 = windows_5utr(len(u5), w_nt)
        winsc = windows_cds(codons, budget, w_cod)
        wins3 = windows_3utr(len(u3), budget, w_nt)

        for pi, (part, (a, b)) in enumerate(wins5.items()):
            for rep in range(reps):
                rng = random.Random(seed + 1000 * i + 131 * pi + rep)
                mut5 = shuffle_nt(u5, a, b, rng)
                rows.append({
                    "tx_id": f"{gene}::5utr::{part}::{rep}",
                    "gene": gene, "region": "5utr", "part": part, "rep": rep,
                    "ref_idx": i, "window_start": a, "window_len": b - a,
                    "n_shuffled": b - a,
                    "utr5_sequence": mut5, "cds_sequence": cds,
                    "utr3_sequence": u3, "abundance": float(row.abundance),
                    "pair_id": pair_id,
                })

        for pi, (part, idx) in enumerate(winsc.items()):
            for rep in range(reps):
                rng = random.Random(seed + 2000 * i + 257 * pi + rep)
                new_codons, n_sh = shuffle_codons(codons, idx, rng)
                if n_sh < w_cod * 3:
                    # a stop codon was protected; keep only exact 30-nt windows
                    continue
                rows.append({
                    "tx_id": f"{gene}::cds::{part}::{rep}",
                    "gene": gene, "region": "cds", "part": part, "rep": rep,
                    "ref_idx": i, "window_start": 3 * int(idx[0]),
                    "window_len": 3 * len(idx), "n_shuffled": n_sh,
                    "utr5_sequence": u5, "cds_sequence": "".join(new_codons),
                    "utr3_sequence": u3, "abundance": float(row.abundance),
                    "pair_id": pair_id,
                })

        for pi, (part, (a, b)) in enumerate(wins3.items()):
            for rep in range(reps):
                rng = random.Random(seed + 3000 * i + 379 * pi + rep)
                mut3 = shuffle_nt(u3, a, b, rng)
                rows.append({
                    "tx_id": f"{gene}::3utr::{part}::{rep}",
                    "gene": gene, "region": "3utr", "part": part, "rep": rep,
                    "ref_idx": i, "window_start": a, "window_len": b - a,
                    "n_shuffled": b - a,
                    "utr5_sequence": u5, "cds_sequence": cds,
                    "utr3_sequence": mut3, "abundance": float(row.abundance),
                    "pair_id": pair_id,
                })

    return pd.DataFrame(rows)


def summarize(raw: pd.DataFrame, out_dir: str) -> None:
    summary_dir = os.path.join(out_dir, "summary")
    os.makedirs(summary_dir, exist_ok=True)
    raw = raw.copy()
    raw["abs_delta"] = raw["delta_te"].abs()

    summary = (raw.groupby(["region", "part"])
               .agg(n=("delta_te", "size"),
                    n_genes=("gene", "nunique"),
                    mean_delta=("delta_te", "mean"),
                    median_delta=("delta_te", "median"),
                    sd_delta=("delta_te", "std"),
                    mean_abs=("abs_delta", "mean"),
                    median_abs=("abs_delta", "median"),
                    mean_n_shuffled=("n_shuffled", "mean"),
                    median_n_shuffled=("n_shuffled", "median"))
               .reset_index())
    summary["part"] = pd.Categorical(summary["part"], PARTS, ordered=True)
    summary = summary.sort_values(["region", "part"]).reset_index(drop=True)
    summary.to_csv(os.path.join(summary_dir, "partition_summary.tsv"),
                   sep="\t", index=False)

    per_gene = (raw.groupby(["gene", "region", "part"])
                .agg(mean_abs=("abs_delta", "mean"),
                     n=("delta_te", "size"),
                     n_shuffled=("n_shuffled", "mean"))
                .reset_index())
    per_gene.to_csv(os.path.join(summary_dir, "partition_by_gene.tsv"),
                    sep="\t", index=False)
    return summary


README = """# Equal-length region windows (30 nt / 10 codons)

每段只打乱一个 **30 nt 窗口**（CDS 为 10 个密码子），窗口放在模型可见区域的
5′ 端、中心、3′ 端。这样不同区域/位置的 |ΔTE| 可以直接比较，不再受
“CDS third 约 360 nt、UTR third 约 30 nt” 的长度差异影响。

## 窗口定义

| 区域 | front | middle | back |
|---|---|---|---|
| 5′UTR | 0–30 nt | 居中 30 nt | 最后 30 nt |
| CDS | 第 1–10 个密码子（跳过 ATG） | 模型可见 CDS 中间的 10 个密码子 | 最后 10 个密码子 |
| 3′UTR | stop 后 30 nt | —（模型看不到长 3′UTR 中段） | 最后 30 nt |

模型可见范围：5′UTR 前 150 nt；CDS 前 220 + 后 60 个密码子；3′UTR 前 40 + 后 40 nt。
窗口只放在模型可见范围内，避免“打乱了但模型没看到”的假阴性。

## 设计

- 固定丰度、固定 marker 条件，context（长度/GC）冻结为参考值 → 只隔离序列塔。
- 每个窗口独立打乱 3 次。
- 5′UTR 要求长度 ≥30 nt；3′UTR 要求 ≥60 nt；CDS 要求模型可见密码子 ≥11。
- CDS 打乱以密码子为单位，保持阅读框；起始密码子与内部 stop 受保护。

## 文件

- `region_partition_raw.tsv`：每个 mutant 的 ΔTE、窗口位置、实际打乱长度。
- `summary/partition_summary.tsv`：按 region × part 汇总。
- `summary/partition_by_gene.tsv`：逐基因均值。

## 注意

- 3′UTR 只报告 front/back：长 3′UTR 的中段不在模型输入里，无法评估。
- CDS 的 middle 是**模型可见 CDS** 的中心；对 CDS >280 codons 的基因，它不是
  整个 CDS 的几何中心。
- 所有 TE 为 PhytoTE 预测值，不是实测值；仅拟南芥一个条件。
"""


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", default=os.path.join(ROOT, "runs", "region_partition_30nt"))
    ap.add_argument("--data", default=os.path.join(ROOT, "data", "te_combined_pair_k3.tsv"))
    ap.add_argument("--run-dir", default=os.path.join(ROOT, "runs", "final_main_markers"))
    ap.add_argument("--gene-list", default=os.path.join(ROOT, "runs", "analysis_genes_50.tsv"))
    ap.add_argument("--pair-id", default="GSE104028|col0aseq")
    ap.add_argument("--n-genes", type=int, default=50)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--window-nt", type=int, default=30)
    ap.add_argument("--window-codons", type=int, default=10)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--summarize-only", action="store_true")
    args = ap.parse_args()

    if args.smoke:
        args.n_genes = min(args.n_genes, 4)
        args.reps = min(args.reps, 1)

    os.makedirs(args.out_dir, exist_ok=True)
    if args.summarize_only:
        raw = pd.read_csv(os.path.join(args.out_dir, "region_partition_raw.tsv"),
                          sep="\t")
        summarize(raw, args.out_dir)
        print(f"[equal-window] summaries rebuilt -> {args.out_dir}")
        return

    genes = load_genes(args.data, args.pair_id, args.n_genes, args.seed,
                       gene_list=args.gene_list)
    if args.n_genes and len(genes) > args.n_genes:
        genes = genes.iloc[: args.n_genes].reset_index(drop=True)
    print(f"[equal-window] {len(genes)} genes")

    scorer = Scorer(args.run_dir, device=args.device, batch_size=args.batch_size,
                    threads=args.threads)
    budget = scorer.cfg.data.mrnabert_budget

    ref_df = pd.DataFrame({
        "tx_id": ["ref::" + str(g) for g in genes["gene"]],
        "utr5_sequence": genes["utr5_sequence"],
        "cds_sequence": genes["cds_sequence"],
        "utr3_sequence": genes["utr3_sequence"],
        "abundance": genes["abundance"].astype(float),
        "pair_id": args.pair_id,
    })
    ref_te = scorer.predict(ref_df)
    ref_ctx = scorer.dataset(ref_df).context
    print(f"[equal-window] reference predictions: {len(ref_te)}")

    raw = build_rows(genes, budget, args.pair_id, args.reps, args.seed,
                     args.window_nt, args.window_codons)
    if raw.empty:
        raise SystemExit("no windows could be built")
    print(f"[equal-window] {len(raw)} mutants")
    pred = scorer.predict(raw, freeze_context=True,
                          ref_context=ref_ctx[raw["ref_idx"].to_numpy()])
    raw["te_ref"] = ref_te[raw["ref_idx"].to_numpy()]
    raw["predicted_TE"] = pred
    raw["delta_te"] = raw["predicted_TE"] - raw["te_ref"]
    raw["abs_delta"] = raw["delta_te"].abs()

    keep = ["gene", "region", "part", "rep", "ref_idx", "window_start",
            "window_len", "n_shuffled", "te_ref", "predicted_TE", "delta_te",
            "abs_delta"]
    raw[keep].to_csv(os.path.join(args.out_dir, "region_partition_raw.tsv"),
                     sep="\t", index=False)
    summarize(raw, args.out_dir)
    with open(os.path.join(args.out_dir, "README.md"), "w", encoding="utf-8") as fh:
        fh.write(README)

    print(f"[equal-window] outputs -> {args.out_dir}")


if __name__ == "__main__":
    main()
