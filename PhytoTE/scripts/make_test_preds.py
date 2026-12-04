#!/usr/bin/env python
"""Materialise per-run test predictions + refreshed metrics for Fig 3.

For every trained PhytoTE run this script

  1. runs ``src.predict --split test`` on ``data/te_combined.tsv`` and writes
     ``runs/<run>/pred_test.tsv`` (tx_id, predicted_TE, abundance, TE);
  2. recomputes ``regression_metrics`` from that file and writes
     ``runs/<run>/test_metrics.json`` -- now including ``rmse`` and ``mae``.

Fig 3's panel suite reads ``pred_test.tsv`` (scatter / per-species / extended
metrics) and ``test_metrics.json`` (comparison tables), so this is the "data"
step that precedes any (re)plotting.

Runs are skipped when ``best.pt`` is missing, and -- unless ``--allow-incomplete``
is given -- when the run has not finished (no ``train_summary.json``), so the two
currently-running ablations are left alone by default.

Examples:
    # the two finished runs (main + context ablation)
    python scripts/make_test_preds.py --runs combined_mrnabert_v2_autou,ablate_context

    # everything that is complete, on a specific GPU
    python scripts/make_test_preds.py --device cuda:1

    # include runs that are still training (their best.pt may still change)
    python scripts/make_test_preds.py --allow-incomplete
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys

import pandas as pd

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# runs (and their data source) that Fig 3 expects; ribonn is trained separately.
PHYTOTE_RUNS = [
    "combined_mrnabert_v2_autou",
    "ablate_context",
    "ablate_abundance",
]


def _is_complete(run_dir: str) -> bool:
    """A finished src.train run has train_summary.json (written after the loop)."""
    return os.path.exists(os.path.join(run_dir, "train_summary.json"))


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", default=",".join(PHYTOTE_RUNS),
                   help="comma-separated run dir names (default: all Fig 3 PhytoTE runs)")
    p.add_argument("--runs-dir", default=os.path.join(PROJECT_ROOT, "runs"))
    p.add_argument("--data", default=os.path.join(PROJECT_ROOT, "data", "te_combined.tsv"))
    p.add_argument("--split", default="test")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--allow-incomplete", action="store_true",
                   help="also process runs without train_summary.json")
    p.add_argument("--force", action="store_true",
                   help="overwrite an existing pred_test.tsv")
    return p.parse_args()


def run_predict(run_dir: str, data: str, split: str, batch_size: int, device: str,
                out_path: str) -> None:
    cmd = [sys.executable, "-m", "src.predict",
           "--output_dir", run_dir,
           "--input", os.path.abspath(data),
           "--split", split,
           "--output", os.path.abspath(out_path),
           "--batch_size", str(batch_size)]
    if device:
        cmd += ["--device", device]
    subprocess.run(cmd, cwd=PROJECT_ROOT, check=True)


def metrics_from_preds(pred_path: str) -> dict:
    sys.path.insert(0, PROJECT_ROOT)
    from src.metrics import regression_metrics
    df = pd.read_csv(pred_path, sep="\t")
    if "TE" not in df.columns or "predicted_TE" not in df.columns:
        raise SystemExit(f"[preds] {pred_path} lacks TE/predicted_TE columns")
    return regression_metrics(df["TE"].to_numpy(float), df["predicted_TE"].to_numpy(float))


def main() -> None:
    args = parse_args()
    runs = [r.strip() for r in args.runs.split(",") if r.strip()]
    done, skipped = [], []
    for name in runs:
        run_dir = os.path.join(args.runs_dir, name)
        pred_path = os.path.join(run_dir, "pred_test.tsv")
        if not os.path.exists(os.path.join(run_dir, "best.pt")):
            skipped.append((name, "no best.pt"))
            continue
        if not args.allow_incomplete and not _is_complete(run_dir):
            skipped.append((name, "still training (no train_summary.json)"))
            continue
        if os.path.exists(pred_path) and not args.force:
            print(f"[preds] {name}: pred_test.tsv exists, refreshing metrics only")
        else:
            print(f"[preds] {name}: predicting split={args.split} -> {pred_path}")
            run_predict(run_dir, args.data, args.split, args.batch_size, args.device, pred_path)
        m = metrics_from_preds(pred_path)
        with open(os.path.join(run_dir, "test_metrics.json"), "w", encoding="utf-8") as fh:
            json.dump(m, fh, indent=2)
        done.append((name, m))
        print(f"[preds] {name}: {m}")

    print(f"\n[preds] done: {len(done)}  skipped: {len(skipped)}")
    for name, m in done:
        print(f"  [OK ] {name:<30s} spearman={m['spearman']:.4f} rmse={m['rmse']:.4f} mae={m['mae']:.4f}")
    for name, why in skipped:
        print(f"  [---] {name:<30s} {why}")


if __name__ == "__main__":
    main()
