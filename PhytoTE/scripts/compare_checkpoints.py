"""Compare two PhytoTE checkpoints and report parameter drift.

Typical use: compare the saturated frozen model with the fine-tuned model whose
mRNABERT backbone was unfrozen.

    python scripts/compare_checkpoints.py \
        --before runs/final_main_markers/best.pt \
        --after  runs/finetune_main_markers/last.pt \
        --out    runs/finetune_main_markers/report/param_delta.tsv

Outputs
-------
* ``<out>``           per-tensor statistics (TSV)
* ``<out>.summary.tsv`` per-module summary (TSV)
* ``--summary-json`` optional machine-readable summary

For every tensor it reports the L2 norm before/after, the L2 norm of the
change, the relative change (``||after-before|| / ||before||``), cosine
similarity, and the max/mean absolute change.  The per-module summary is what
answers "which parts of the model actually moved during fine-tuning".
"""
from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict
from typing import Dict, Iterable, List

import torch


def group_of(key: str) -> str:
    """Map a parameter name to a readable module group."""
    parts = key.split(".")
    if key.startswith("seq_encoder.bert.encoder.layer.") and len(parts) > 4:
        return f"seq_encoder.bert.encoder.layer.{parts[4]}"
    if key.startswith("seq_encoder.bert.embeddings."):
        return "seq_encoder.bert.embeddings"
    if key.startswith("seq_encoder.bert.pooler."):
        return "seq_encoder.bert.pooler"
    if key.startswith("seq_encoder.seq_module."):
        return "seq_encoder.seq_module"
    if key.startswith("seq_encoder.region_embed."):
        return "seq_encoder.region_embed"
    return parts[0] if parts else key


def load_state(path: str) -> Dict[str, torch.Tensor]:
    if not os.path.isfile(path):
        raise FileNotFoundError(path)
    state = torch.load(path, map_location="cpu")
    # Accept a plain state_dict or a {"state_dict": ...} wrapper.
    if isinstance(state, dict) and "state_dict" in state and isinstance(state["state_dict"], dict):
        state = state["state_dict"]
    if not isinstance(state, dict):
        raise TypeError(f"{path}: expected a state_dict, got {type(state).__name__}")
    return state


def fmt(value: float) -> str:
    return f"{value:.6g}"


def write_tsv(path: str, header: Iterable[str], rows: Iterable[Iterable]) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("\t".join(header) + "\n")
        for row in rows:
            handle.write("\t".join(str(v) for v in row) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--before", required=True, help="checkpoint before fine-tuning")
    parser.add_argument("--after", required=True, help="checkpoint after fine-tuning")
    parser.add_argument("--out", default="param_delta.tsv", help="per-tensor TSV")
    parser.add_argument(
        "--summary-json", default=None, help="optional JSON summary path"
    )
    parser.add_argument(
        "--top", type=int, default=15, help="number of most-changed tensors to print"
    )
    args = parser.parse_args()

    before = load_state(args.before)
    after = load_state(args.after)
    keys_before, keys_after = set(before), set(after)
    if keys_before != keys_after:
        missing_after = sorted(keys_before - keys_after)
        missing_before = sorted(keys_after - keys_before)
        raise KeyError(
            "checkpoint key mismatch: "
            f"{len(missing_after)} only in before ({missing_after[:3]}...), "
            f"{len(missing_before)} only in after ({missing_before[:3]}...)"
        )

    rows: List[dict] = []
    groups: Dict[str, dict] = defaultdict(
        lambda: {
            "tensors": 0,
            "params": 0,
            "norm_before_sq": 0.0,
            "norm_after_sq": 0.0,
            "delta_sq": 0.0,
            "dot_ba": 0.0,
            "max_abs": 0.0,
            "abs_sum": 0.0,
        }
    )

    for key in sorted(before):
        b = before[key].detach().float().cpu()
        a = after[key].detach().float().cpu()
        if b.shape != a.shape:
            raise ValueError(f"{key}: shape mismatch {tuple(b.shape)} vs {tuple(a.shape)}")
        d = a - b
        numel = b.numel()
        # Use float64 for norms/dot products: float32 accumulation over 9M+
        # elements is inaccurate enough to move cosine away from 1.0.
        bd = b.reshape(-1).double()
        ad = a.reshape(-1).double()
        nb = float(torch.linalg.vector_norm(bd)) if numel else 0.0
        na = float(torch.linalg.vector_norm(ad)) if numel else 0.0
        nd = float(torch.linalg.vector_norm(d.reshape(-1).double())) if numel else 0.0
        max_abs = float(d.abs().max()) if numel else 0.0
        mean_abs = float(d.abs().mean()) if numel else 0.0
        dot = float(torch.dot(bd, ad)) if numel else 0.0
        cosine = dot / (nb * na + 1e-12)
        rel = nd / (nb + 1e-12)
        group = group_of(key)
        rows.append(
            {
                "group": group,
                "key": key,
                "shape": "x".join(str(v) for v in b.shape),
                "numel": numel,
                "norm_before": nb,
                "norm_after": na,
                "delta_norm": nd,
                "rel_delta": rel,
                "cosine": cosine,
                "max_abs_delta": max_abs,
                "mean_abs_delta": mean_abs,
            }
        )
        g = groups[group]
        g["tensors"] += 1
        g["params"] += numel
        g["norm_before_sq"] += nb * nb
        g["norm_after_sq"] += na * na
        g["delta_sq"] += nd * nd
        g["dot_ba"] += dot
        g["max_abs"] = max(g["max_abs"], max_abs)
        g["abs_sum"] += mean_abs * numel

    group_rows = []
    for group, g in groups.items():
        nb = g["norm_before_sq"] ** 0.5
        na = g["norm_after_sq"] ** 0.5
        nd = g["delta_sq"] ** 0.5
        rel = nd / (nb + 1e-12)
        cosine = g["dot_ba"] / (nb * na + 1e-12)
        mean_abs = g["abs_sum"] / max(1, g["params"])
        group_rows.append(
            {
                "group": group,
                "tensors": g["tensors"],
                "params": g["params"],
                "norm_before": nb,
                "norm_after": na,
                "delta_norm": nd,
                "rel_delta": rel,
                "cosine": cosine,
                "max_abs_delta": g["max_abs"],
                "mean_abs_delta": mean_abs,
            }
        )
    group_rows.sort(key=lambda r: r["delta_norm"], reverse=True)

    total_params = sum(r["numel"] for r in rows)
    total_norm_before = sum(r["norm_before"] ** 2 for r in rows) ** 0.5
    total_norm_after = sum(r["norm_after"] ** 2 for r in rows) ** 0.5
    total_delta = sum(r["delta_norm"] ** 2 for r in rows) ** 0.5
    total_dot = sum(
        r["cosine"] * r["norm_before"] * r["norm_after"] for r in rows
    )
    global_cosine = total_dot / (total_norm_before * total_norm_after + 1e-12)
    global_rel = total_delta / (total_norm_before + 1e-12)

    header = [
        "group",
        "key",
        "shape",
        "numel",
        "norm_before",
        "norm_after",
        "delta_norm",
        "rel_delta",
        "cosine",
        "max_abs_delta",
        "mean_abs_delta",
    ]
    write_tsv(
        args.out,
        header,
        ([r[k] for k in header] for r in rows),
    )
    summary_path = os.path.splitext(args.out)[0] + ".summary.tsv"
    write_tsv(
        summary_path,
        [
            "group",
            "tensors",
            "params",
            "norm_before",
            "norm_after",
            "delta_norm",
            "rel_delta",
            "cosine",
            "max_abs_delta",
            "mean_abs_delta",
        ],
        (
            [
                r["group"],
                r["tensors"],
                r["params"],
                fmt(r["norm_before"]),
                fmt(r["norm_after"]),
                fmt(r["delta_norm"]),
                fmt(r["rel_delta"]),
                fmt(r["cosine"]),
                fmt(r["max_abs_delta"]),
                fmt(r["mean_abs_delta"]),
            ]
            for r in group_rows
        ),
    )

    top = sorted(rows, key=lambda r: r["delta_norm"], reverse=True)[: args.top]
    top_rel = sorted(
        (r for r in rows if r["norm_before"] > 1e-6),
        key=lambda r: r["rel_delta"],
        reverse=True,
    )[: args.top]

    print(f"before: {args.before}")
    print(f"after : {args.after}")
    print(f"parameters: {total_params:,}")
    print(f"global ||delta||: {total_delta:.6g}")
    print(f"global relative delta: {global_rel:.6g}")
    print(f"global cosine: {global_cosine:.6f}")
    print()
    print(f"Top {len(top)} tensors by ||delta||:")
    print(f"  {'delta_norm':>12}  {'rel_delta':>10}  key")
    for r in top:
        print(f"  {r['delta_norm']:12.4g}  {r['rel_delta']:10.4g}  {r['key']}")
    print()
    print(f"Top {len(top_rel)} tensors by relative change:")
    print(f"  {'rel_delta':>10}  {'delta_norm':>12}  key")
    for r in top_rel:
        print(f"  {r['rel_delta']:10.4g}  {r['delta_norm']:12.4g}  {r['key']}")
    print()
    print("Per-module summary (sorted by ||delta||):")
    print(
        f"  {'group':45s} {'params':>12} {'||before||':>11} "
        f"{'||delta||':>10} {'rel':>8} {'cos':>8}"
    )
    for r in group_rows:
        print(
            f"  {r['group'][:45]:45s} {r['params']:12,d} {r['norm_before']:11.4g} "
            f"{r['delta_norm']:10.4g} {r['rel_delta']:8.4g} {r['cosine']:8.4f}"
        )

    summary = {
        "before": args.before,
        "after": args.after,
        "total_params": total_params,
        "global": {
            "norm_before": total_norm_before,
            "norm_after": total_norm_after,
            "delta_norm": total_delta,
            "rel_delta": global_rel,
            "cosine": global_cosine,
        },
        "groups": {r["group"]: r for r in group_rows},
        "top_by_delta": top,
        "top_by_relative_delta": top_rel,
        "tensors": rows,
    }
    if args.summary_json:
        os.makedirs(os.path.dirname(os.path.abspath(args.summary_json)), exist_ok=True)
        with open(args.summary_json, "w", encoding="utf-8") as handle:
            json.dump(summary, handle, indent=2)
    print()
    print(f"wrote {args.out}")
    print(f"wrote {summary_path}")
    if args.summary_json:
        print(f"wrote {args.summary_json}")


if __name__ == "__main__":
    main()
