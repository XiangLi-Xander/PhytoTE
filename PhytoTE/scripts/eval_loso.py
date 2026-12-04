"""Leave-one-species-out (LOSO) evaluation of the matrix pipeline.

For every held-out species: train PhytoTE on the remaining organism labels,
then predict the held-out species *as a matrix* and score every cell plus the
per-condition correlation.  Because the condition representation is the
translation-marker panel (available for unseen conditions), this measures
zero-shot transfer to a species the model has never seen.

    python scripts/eval_loso.py --holdout bna cre gmx osa osaind sbi sly tae \
        --epochs 30

Training is the expensive part and runs as a subprocess of PhytoTE; use
``--dry-run`` to only build the fold tables.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys

import numpy as np
import pandas as pd
import yaml

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from ptm import matrix_io  # noqa: E402
from ptm.predictor import predict_cells, resolve_device  # noqa: E402
from src.metrics import regression_metrics  # noqa: E402  (vendored PhytoTE)

DEFAULT_HOLDOUT = ["bna", "cre", "gmx", "osa", "osaind", "sbi", "sly", "tae"]


def build_fold(tag: str, holdout: list, data: str, work: str) -> tuple:
    table = os.path.join(work, f"species_{tag}.tsv")
    meta = os.path.join(work, f"species_{tag}.json")
    cmd = [sys.executable, os.path.join(PROJECT_ROOT, "scripts", "build_loso_splits.py"),
           "--data", data, "--out", table, "--meta", meta, "--holdout", *holdout]
    subprocess.run(cmd, check=True)
    return table, meta


def make_config(base: str, table: str, out_dir: str, epochs: int, cfg_path: str) -> dict:
    cfg = yaml.safe_load(open(base))
    cfg["data"]["path"] = table
    cfg["output_dir"] = out_dir
    cfg.setdefault("train", {})
    if epochs:
        cfg["train"]["epochs"] = epochs
    with open(cfg_path, "w") as fh:
        yaml.safe_dump(cfg, fh, sort_keys=False)
    return cfg


def evaluate_fold(tag: str, holdout: list, base_cfg: str, data: str, work: str,
                  epochs: int, device, batch_size: int, dry_run: bool, skip_train: bool):
    table, meta = build_fold(tag, holdout, data, work)
    out_dir = os.path.join(work, f"loso_{tag}")
    cfg_path = os.path.join(work, f"species_{tag}.yml")
    cfg = make_config(base_cfg, table, out_dir, epochs, cfg_path)
    if dry_run:
        print(f"[loso] {tag}: table + config ready ({cfg_path})")
        return None

    if not skip_train:
        cmd = [sys.executable, "-m", "src.train", "--config", cfg_path,
               "--output_dir", out_dir]
        print(f"[loso] {tag}: training -> {out_dir}")
        subprocess.run(cmd, cwd=PROJECT_ROOT, check=True)

    full = pd.read_csv(table, sep="\t", dtype={"pair_id": str})
    test = full[full["split"] == "test"].reset_index(drop=True)
    seq = test[["tx_id", "utr5_sequence", "cds_sequence", "utr3_sequence"]].drop_duplicates("tx_id")
    tpm = test.pivot_table(index="tx_id", columns="pair_id", values="abundance", aggfunc="first")
    truth = test.pivot_table(index="tx_id", columns="pair_id", values="TE", aggfunc="first")

    markers = (cfg.get("data", {}).get("translation_markers") or {}).get("path")
    if markers and not os.path.isabs(markers):
        markers = os.path.join(PROJECT_ROOT, markers)
    cells = matrix_io.expand_cells(tpm, seq)
    preds = predict_cells(cells, out_dir, device, batch_size=batch_size, markers_path=markers)
    mat = matrix_io.reassemble(cells["tx_id"], cells["pair_id"], preds)

    genes = mat.index.intersection(truth.index)
    conds = mat.columns.intersection(truth.columns)
    P = mat.loc[genes, conds].to_numpy(dtype=float)
    T = truth.loc[genes, conds].to_numpy(dtype=float)
    m = np.isfinite(P) & np.isfinite(T)
    overall = regression_metrics(T[m], P[m])
    overall.update(fold=tag, holdout=",".join(holdout), n_conditions=len(conds),
                   n_cells=int(m.sum()))

    # per-cell predictions (for downstream plotting / scatter panels)
    pred_long = mat.loc[genes, conds].stack(dropna=False).rename("pred").reset_index()
    pred_long.columns = ["tx_id", "pair_id", "pred"]
    true_long = truth.loc[genes, conds].stack(dropna=False).rename("TE").reset_index()
    true_long.columns = ["tx_id", "pair_id", "TE"]
    cells_df = pred_long.merge(true_long, on=["tx_id", "pair_id"], how="inner")
    if "species" in test.columns:
        smap = test[["tx_id", "species"]].drop_duplicates("tx_id")
        cells_df = cells_df.merge(smap, on="tx_id", how="left")
    cells_df = cells_df[np.isfinite(cells_df["pred"]) & np.isfinite(cells_df["TE"])]
    cells_df.to_csv(os.path.join(work, f"pred_{tag}.tsv"), sep="\t", index=False)

    rows = []
    for j, c in enumerate(conds):
        pm, tm = P[:, j], T[:, j]
        mm = np.isfinite(pm) & np.isfinite(tm)
        if mm.sum() >= 3:
            met = regression_metrics(tm[mm], pm[mm])
            met["condition"] = c
            rows.append(met)
    per_cond = pd.DataFrame(rows)
    if not per_cond.empty:
        overall["per_condition_spearman"] = float(per_cond["spearman"].mean())
        overall["per_condition_pearson"] = float(per_cond["pearson"].mean())
        overall["per_condition_r2"] = float(per_cond["r2"].mean())
        per_cond.to_csv(os.path.join(work, f"per_condition_{tag}.tsv"), sep="\t", index=False)
    print(f"[loso] {tag}: {json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in overall.items()})}")
    return overall


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--holdout", nargs="+", default=DEFAULT_HOLDOUT,
                   help="species tags to hold out one at a time (default: all except ath, zma)")
    p.add_argument("--group", nargs="*", default=None,
                   help="optional comma-separated groups held out together, e.g. osa,osaind")
    p.add_argument("--shard", type=int, default=0,
                   help="run only folds with index % nshards == shard (GPU sharding)")
    p.add_argument("--nshards", type=int, default=1,
                   help="total number of shards; shard k handles folds[k::nshards]")
    p.add_argument("--epochs", type=int, default=0, help="override train.epochs (0 = config)")
    p.add_argument("--data", default=os.path.join(PROJECT_ROOT, "data", "te_combined_pair_k3.tsv"))
    p.add_argument("--base-config", default=os.path.join(PROJECT_ROOT, "config", "loco_base.yml"))
    p.add_argument("--work", default=os.path.join(PROJECT_ROOT, "runs", "loso"))
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--device", default=None)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--skip-train", action="store_true",
                   help="reuse an existing checkpoint in runs/loso/loso_<tag>")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    os.makedirs(args.work, exist_ok=True)
    device = resolve_device(args.device)

    # Fold definition: either explicit groups, or one species per fold.
    if args.group:
        folds = [g.split(",") for g in args.group]
    else:
        folds = [[t] for t in args.holdout]
    if args.nshards > 1:
        folds = folds[args.shard::args.nshards]
        print(f"[loso] shard {args.shard}/{args.nshards}: {[ '+'.join(f) for f in folds ]}", flush=True)

    results = []
    for holdout in folds:
        tag = "+".join(holdout)
        res = evaluate_fold(tag, holdout, args.base_config, args.data, args.work,
                            args.epochs, device, args.batch_size, args.dry_run, args.skip_train)
        if res:
            results.append(res)
    if results:
        df = pd.DataFrame(results)
        cols = ["fold", "holdout", "n_conditions", "n_cells", "pearson", "spearman", "r2",
                "per_condition_spearman", "per_condition_r2"]
        summary = df[[c for c in cols if c in df.columns]].round(4)
        print("\n[loso] summary:\n", summary.to_string(index=False))
        print("[loso] mean spearman:", round(float(df["spearman"].mean()), 4),
              "| mean per-condition spearman:", round(float(df["per_condition_spearman"].mean()), 4))
        name = "loso_summary.tsv" if args.nshards <= 1 else f"loso_summary_shard{args.shard}.tsv"
        summary.to_csv(os.path.join(args.work, name), sep="\t", index=False)
        print(f"[loso] wrote {os.path.join(args.work, name)}")


if __name__ == "__main__":
    main()
