"""Full-run report: all metrics for a trained PhytoTE run (Fig-3 style).

Loads a checkpoint, predicts the test split as a (gene, condition) table, and
writes every metric we care about:

  runs/<name>/report/report_overall.json     overall mse/rmse/mae/pearson/spearman/r2
  runs/<name>/report/per_species.tsv         same metrics per species
  runs/<name>/report/per_condition.tsv       per held-out/all condition metrics
  runs/<name>/report/pred_test_long.tsv      tx_id, pair_id, species, pred, truth
  runs/<name>/report/report.md               human-readable summary
  runs/<name>/report/model_params.json       parameter counts + training summary

    python scripts/report_run.py --run runs/final_main_markers
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from ptm import matrix_io  # noqa: E402
from ptm.predictor import build_model, marker_matrix_for, resolve_device  # noqa: E402
from src.io_utils import context_ref_from_meta, context_stats_from_meta, get_tokenizer_vocab  # noqa: E402
from src.data import TEDataset, make_collate  # noqa: E402
from src.io_utils import move_batch  # noqa: E402
from src.metrics import regression_metrics  # noqa: E402
import torch  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", required=True, help="run directory (best.pt + meta.json)")
    p.add_argument("--data", default=os.path.join(PROJECT_ROOT, "data", "te_combined_pair_k3.tsv"))
    p.add_argument("--split-column", default="split")
    p.add_argument("--eval-splits", nargs="*", default=["test", "valid"])
    p.add_argument("--markers", default=os.path.join(PROJECT_ROOT, "data", "translation_markers.tsv"))
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--device", default=None)
    return p.parse_args()


def backbone_was_frozen(meta: dict) -> bool:
    """Whether the saved checkpoint was trained with the mRNABERT backbone frozen.

    The frozen-BERT cache is only valid in this case.  A run is considered
    fine-tuned if ``freeze_epochs=0`` (backbone trainable from the start) or if
    an auto-freeze run actually reached its unfreeze epoch.
    """
    train_cfg = (meta.get("config") or {}).get("train", {}) or {}
    freeze_epochs = int(train_cfg.get("freeze_epochs", 0) or 0)
    freeze_mode = str(train_cfg.get("freeze_mode", "fixed") or "fixed").lower()
    return (freeze_epochs > 0 or freeze_mode == "auto") and meta.get("unfreeze_epoch") is None


def predict_long(df, run_dir, device, markers_path, batch_size):
    cfg, meta, model = build_model(run_dir, device)
    vocab = get_tokenizer_vocab(cfg)
    mean, std = context_stats_from_meta(meta)
    marker_matrix = marker_matrix_for(cfg, meta, df, markers_path)

    # Use the frozen-backbone cache when available: skips re-running mRNABERT
    # (far faster and avoids flaky GPU allocator issues on this box).
    #
    # The cache stores hidden states from the *pretrained, frozen* backbone, so
    # it is only valid if the checkpoint's backbone was never unfrozen.  For a
    # fine-tuned run (freeze_epochs=0, or an auto-freeze run that unfroze) the
    # cache would bypass the trained backbone and silently change the metrics.
    backbone_frozen = backbone_was_frozen(meta)
    cache_dir = str(cfg.data.get("bert_cache") or "")
    use_cache = (
        cache_dir and os.path.isdir(cache_dir)
        and bool(cfg.model.mrnabert.get("pretrained", True))
        and os.path.exists(os.path.join(cache_dir, "index.npz"))
        and backbone_frozen
    )
    if cache_dir and not backbone_frozen:
        print("[report] BERT cache disabled: this checkpoint has a trained backbone")
    if use_cache:
        from src.data import BERTCache, CachedBERTDataset, make_cached_collate
        cache = BERTCache(cache_dir, in_ram=False)
        tx = df["tx_id"].astype(str)
        if tx.map(lambda t: cache.has(t)).all():
            ds = CachedBERTDataset(df, cache, cfg, context_mean=mean, context_std=std,
                                   marker_matrix=marker_matrix)
            loader = DataLoader(ds, batch_size=batch_size, shuffle=False,
                                collate_fn=make_cached_collate())
            print("[report] using BERT cache (frozen backbone skipped)")
        else:
            use_cache = False
    if not use_cache:
        ds = TEDataset(df, cfg, vocab=vocab, context_mean=mean, context_std=std,
                       context_ref=context_ref_from_meta(meta), marker_matrix=marker_matrix)
        loader = DataLoader(ds, batch_size=batch_size, shuffle=False, collate_fn=make_collate())

    preds = []
    with torch.no_grad():
        for batch in loader:
            preds.append(model(move_batch(batch, device)).float().cpu().numpy())
    return np.concatenate(preds)


def grouped_metrics(long_df, group_col):
    rows = []
    for key, g in long_df.groupby(group_col):
        if len(g) < 3:
            continue
        m = regression_metrics(g["TE"].to_numpy(float), g["pred"].to_numpy(float))
        m[group_col] = key
        m["n"] = len(g)
        rows.append(m)
    return pd.DataFrame(rows)


def main():
    args = parse_args()
    device = resolve_device(args.device)
    run_dir = os.path.abspath(args.run)
    out_dir = os.path.join(run_dir, "report")
    os.makedirs(out_dir, exist_ok=True)

    table = pd.read_csv(args.data, sep="\t", dtype={"pair_id": str, "tx_id": str})
    records = []
    for split in args.eval_splits:
        sub = table[table[args.split_column] == split]
        if sub.empty:
            continue
        seq = sub[["tx_id", "utr5_sequence", "cds_sequence", "utr3_sequence"]].drop_duplicates("tx_id")
        tpm = sub.pivot_table(index="tx_id", columns="pair_id", values="abundance", aggfunc="first")
        cells = matrix_io.expand_cells(tpm, seq)
        if cells.empty:
            continue
        preds = predict_long(cells, run_dir, device, args.markers, args.batch_size)
        # attach species + truth
        meta_cols = sub[["tx_id", "pair_id", "species", "TE"]].drop_duplicates(["tx_id", "pair_id"])
        cells["pred"] = preds
        cells = cells.merge(meta_cols, on=["tx_id", "pair_id"], how="left")
        cells["split"] = split
        records.append(cells[["tx_id", "pair_id", "species", "split", "abundance", "pred", "TE"]])
        print(f"[report] {split}: {len(cells)} cells")
    long_df = pd.concat(records, ignore_index=True)
    long_df.to_csv(os.path.join(out_dir, "pred_test_long.tsv"), sep="\t", index=False)

    overall = {}
    for split, g in long_df.groupby("split"):
        overall[split] = regression_metrics(g["TE"].to_numpy(float), g["pred"].to_numpy(float))
        overall[split]["n"] = len(g)
    with open(os.path.join(out_dir, "report_overall.json"), "w") as fh:
        json.dump(overall, fh, indent=2)

    test_df = long_df[long_df["split"] == "test"]
    per_species = grouped_metrics(test_df, "species")
    per_condition = grouped_metrics(test_df, "pair_id")
    per_species.to_csv(os.path.join(out_dir, "per_species.tsv"), sep="\t", index=False)
    per_condition.to_csv(os.path.join(out_dir, "per_condition.tsv"), sep="\t", index=False)

    # parameter counts + training summary
    from src.io_utils import load_artifacts
    from src.model import PhytoTE
    cfg, meta, state = load_artifacts(run_dir)
    model = PhytoTE(cfg)
    # Report trainable parameters for the checkpoint as it was trained: a
    # frozen-backbone run has only the head/context/fusion trained, even though
    # the backbone weights are stored in best.pt.
    if getattr(model, "seq_encoder", None) is not None and backbone_was_frozen(meta):
        for p in model.seq_encoder.bert.parameters():
            p.requires_grad = False
    params = {
        "total": int(sum(p.numel() for p in model.parameters())),
        "trainable": int(sum(p.numel() for p in model.parameters() if p.requires_grad)),
        "use_markers": bool(cfg.model.get("use_markers", False)),
        "use_condition": bool(cfg.model.get("use_condition", False)),
        "marker_dim": int(cfg.model.get("marker_dim", 0) or 0),
        "marker_columns": meta.get("marker_columns"),
    }
    hist_path = os.path.join(run_dir, "history.json")
    summary_path = os.path.join(run_dir, "train_summary.json")
    if os.path.exists(hist_path):
        hist = json.load(open(hist_path))
        params["epochs_run"] = len(hist)
        params["best_epoch"] = meta.get("epoch")
    if os.path.exists(summary_path):
        params["train_summary"] = json.load(open(summary_path))
    with open(os.path.join(out_dir, "model_params.json"), "w") as fh:
        json.dump(params, fh, indent=2)

    lines = [f"# Full report — {os.path.basename(run_dir)}", ""]
    lines.append(f"- parameters: total={params['total']:,} trainable={params['trainable']:,}")
    lines.append(f"- use_markers={params['use_markers']} use_condition={params['use_condition']} "
                 f"marker_dim={params['marker_dim']}")
    lines.append(f"- markers ({len(params['marker_columns'] or [])}): {params['marker_columns']}")
    lines.append(f"- epochs run: {params.get('epochs_run')} best epoch: {params.get('best_epoch')}")
    lines.append("")
    lines.append("## Overall")
    lines.append("| split | n | mse | rmse | mae | pearson | spearman | r2 |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for split, m in overall.items():
        lines.append(f"| {split} | {m['n']} | " + " | ".join(
            f"{m[k]:.4f}" for k in ("mse", "rmse", "mae", "pearson", "spearman", "r2")) + " |")
    lines.append("")
    lines.append("## Per-species (test)")
    lines.append("| species | n | pearson | spearman | r2 |")
    lines.append("|---|---|---|---|---|")
    for _, r in per_species.sort_values("n", ascending=False).iterrows():
        lines.append(f"| {r['species']} | {int(r['n'])} | {r['pearson']:.4f} | "
                     f"{r['spearman']:.4f} | {r['r2']:.4f} |")
    if not per_condition.empty:
        lines.append("")
        lines.append(f"- per-condition mean: spearman={per_condition['spearman'].mean():.4f} "
                     f"pearson={per_condition['pearson'].mean():.4f} r2={per_condition['r2'].mean():.4f} "
                     f"({len(per_condition)} conditions)")
    with open(os.path.join(out_dir, "report.md"), "w") as fh:
        fh.write("\n".join(lines) + "\n")

    print("\n".join(lines))
    print(f"\n[report] wrote {out_dir}/report.md (+ per_species/per_condition/report_overall/model_params)")


if __name__ == "__main__":
    main()
