"""Re-draw every figure from saved drawing inputs (no retraining).

Inputs live in ``<results>/data`` (written by ``src.analyze``); outputs are
600 dpi TIFF (plus PNG) panels in ``<results>``.

    python -m src.make_figures --data_dir results/data --out_dir results
"""
from __future__ import annotations

import argparse
import json
import os

from . import figures as FG


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Re-render figures from saved inputs")
    p.add_argument("--data_dir", default="results/data")
    p.add_argument("--out_dir", default="results")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.data_dir, "meta.json"), "r", encoding="utf-8") as fh:
        meta = json.load(fh)
    print(f"[make_figures] model={meta.get('model')} modes={meta.get('modes')}")
    for mode in meta["modes"]:
        res = FG.load_mode(args.data_dir, mode)
        FG.render_mode(res, args.out_dir)
    print(f"[make_figures] done -> {args.out_dir}")


if __name__ == "__main__":
    main()
