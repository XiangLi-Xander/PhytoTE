"""Full traditional-ML analysis: scatter, feature-set ablation, importance.

Runs two settings and writes RiboNN-style figures into ``--out_dir``:

* ``agnostic``    : one model trained on all species (species-agnostic);
* ``per_species`` : one model per species.

Example:
    python -m src.analyze --out_dir results
"""
from __future__ import annotations

import argparse
import json
import os
import time
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from . import data as D
from . import figures as FG
from . import models as M
from .feature_groups import GROUP_ORDER, group_of
from .metrics import regression_metrics
from .train import _feature_importance, set_seed

SHORT = {
    "Abundance (TPM)": "Abund",
    "Length": "Length",
    "UTR5 composition": "UTR5",
    "CDS composition": "CDS",
    "UTR3 composition": "UTR3",
    "Codon usage": "Codon",
    "Amino-acid composition": "AA",
    "Regulatory motifs": "Reg",
    "Other": "Other",
}
N_BOOT = 300


# --------------------------------------------------------------------------- #
def make_configs(groups: List[str]) -> List[dict]:
    all_set = set(groups)
    configs = [{"name": "All", "short": "All", "include": set(all_set)}]
    for g in groups:
        configs.append({"name": f"-{g}", "short": f"-{SHORT[g]}", "include": all_set - {g}})
    configs.append({"name": "Abundance only", "short": "Abund. only",
                    "include": {"Abundance (TPM)"}})
    return configs


def columns_for(names: List[str], include: set) -> np.ndarray:
    return np.array([i for i, n in enumerate(names) if group_of(n) in include], dtype=int)


def permutation_importance(
    est, Xte: np.ndarray, yte: np.ndarray, cols: np.ndarray, names: List[str],
    seed: int, max_rows: int = 6000, n_repeats: int = 8,
) -> pd.DataFrame:
    """Model-agnostic permutation importance (works for HistGradientBoosting)."""
    from sklearn.inspection import permutation_importance as sk_perm
    if len(yte) > max_rows:
        rng = np.random.RandomState(seed)
        idx = rng.choice(len(yte), max_rows, replace=False)
        Xte, yte = Xte[idx], yte[idx]
    res = sk_perm(est, Xte, yte, scoring="r2", n_repeats=n_repeats,
                  random_state=seed, n_jobs=1)
    return pd.DataFrame({
        "feature": [names[c] for c in cols],
        "importance": res.importances_mean,
        "std": res.importances_std,
    })


def units_for(mode: str, df: pd.DataFrame) -> Dict[str, np.ndarray]:
    if mode == "agnostic":
        return {"all": np.ones(len(df), dtype=bool)}
    return {sp: (df["species"] == sp).to_numpy() for sp in FG.SPECIES_ORDER}


# --------------------------------------------------------------------------- #
def bootstrap_r2(y: np.ndarray, p: np.ndarray, rng: np.random.RandomState, n_boot: int):
    n = len(y)
    vals = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.randint(0, n, n)
        vals[b] = FG._r2(y[idx], p[idx])
    return vals


def run_mode(
    mode: str,
    df: pd.DataFrame,
    X: np.ndarray,
    names: List[str],
    model_name: str,
    seed: int,
    n_jobs: int,
) -> dict:
    groups = [g for g in GROUP_ORDER if any(group_of(n) == g for n in names)]
    configs = make_configs(groups)
    units = units_for(mode, df)
    y = df["TE"].to_numpy(np.float64)
    species = df["species"].to_numpy() if "species" in df.columns else np.array([""] * len(df))

    print(f"\n===== mode={mode} | units={list(units)} | configs={len(configs)} =====")

    # y / pred / species pooled over units, aligned per config
    pooled: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    importances: Dict[str, pd.DataFrame] = {}
    full_est: Dict[str, Tuple[object, np.ndarray, np.ndarray, np.ndarray]] = {}

    for cfg in configs:
        cols = columns_for(names, cfg["include"])
        ys, ps, sps = [], [], []
        t0 = time.time()
        for unit_name, unit_mask in units.items():
            fit = unit_mask & df["split"].isin(["train", "valid"]).to_numpy()
            test = unit_mask & (df["split"] == "test").to_numpy()
            est = M.build_model(model_name, seed=seed, n_jobs=n_jobs)
            est.fit(X[fit][:, cols], y[fit])
            pred = est.predict(X[test][:, cols])
            ys.append(y[test])
            ps.append(pred)
            sps.append(species[test])
            if cfg["name"] == "All":
                full_est[unit_name] = (est, X[test][:, cols], y[test], cols)
        pooled[cfg["name"]] = (np.concatenate(ys), np.concatenate(ps), np.concatenate(sps))
        print(f"  [{cfg['short']:<12}] fit {len(units)} unit(s) in {time.time()-t0:.1f}s")

    # ---- scores -----------------------------------------------------------
    y_all, p_all, sp_all = pooled["All"]
    rng = np.random.RandomState(seed)
    boot_idx = [rng.randint(0, len(y_all), len(y_all)) for _ in range(N_BOOT)]
    r2_all_boot = np.array([FG._r2(y_all[i], p_all[i]) for i in boot_idx])

    scores: Dict[str, dict] = {}
    pvalues: Dict[str, float] = {}
    for cfg in configs:
        name = cfg["name"]
        yy, pp, ss = pooled[name]
        r2_boot = np.array([FG._r2(yy[i], pp[i]) for i in boot_idx])
        per_species = {}
        per_species_r2corr = {}
        for sp in FG.SPECIES_ORDER:
            m = ss == sp
            if m.sum() >= 2:
                per_species[sp] = float(FG._r2(yy[m], pp[m]))
                per_species_r2corr[sp] = float(FG._pearson(yy[m], pp[m]) ** 2)
        scores[name] = {
            "mean": float(r2_boot.mean()),
            "point": float(FG._r2(yy, pp)),
            "lo": float(np.percentile(r2_boot, 2.5)),
            "hi": float(np.percentile(r2_boot, 97.5)),
            "per_species": per_species,
            "per_species_r2corr": per_species_r2corr,
            "metrics": regression_metrics(yy, pp),
        }
        if name != "All":
            diff = r2_all_boot - r2_boot
            pval = 2.0 * min(float((diff <= 0).mean()), float((diff >= 0).mean()))
            pvalues[name] = float(np.clip(pval, 1e-4, 1.0))

    # ---- scatter (All config) --------------------------------------------
    scatter: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    for sp in FG.SPECIES_ORDER:
        m = sp_all == sp
        if m.sum():
            scatter[sp] = (y_all[m], p_all[m])
    scatter["all"] = (y_all, p_all)

    # ---- importance (All config) -----------------------------------------
    for unit_name, (est, Xte, yte, cols) in full_est.items():
        imp = _feature_importance(est, names)
        if imp is None:  # e.g. HistGradientBoosting has no built-in importances
            importances[unit_name] = permutation_importance(
                est, Xte, yte, cols, names, seed=seed
            )
        else:
            importances[unit_name] = pd.DataFrame({
                "feature": names, "importance": imp, "std": 0.0,
            })

    return {
        "mode": mode,
        "model": model_name,
        "n_features": len(names),
        "configs": configs,
        "groups": groups,
        "scores": scores,
        "pvalues": pvalues,
        "scatter": scatter,
        "importances": importances,
        "pooled_metrics": regression_metrics(y_all, p_all),
    }


# --------------------------------------------------------------------------- #
def save_plot_data(res: dict, out_dir: str) -> str:
    """Persist every input needed to redraw the panels (no retraining needed)."""
    data_dir = os.path.join(out_dir, "data")
    os.makedirs(data_dir, exist_ok=True)
    mode = res["mode"]
    tag = FG.mode_tag(mode)

    arrays = {}
    for key, (y, p) in res["scatter"].items():
        arrays[f"y_{key}"] = y
        arrays[f"p_{key}"] = p
    np.savez(os.path.join(data_dir, f"scatter_{tag}.npz"), **arrays)

    ablation = {
        "configs": [{"name": c["name"], "short": c["short"],
                     "include": sorted(c["include"])} for c in res["configs"]],
        "groups": res["groups"],
        "scores": {k: {kk: vv for kk, vv in v.items()
                       if kk not in ("per_species", "per_species_r2corr")}
                   for k, v in res["scores"].items()},
        "scores_per_species": {k: v["per_species"] for k, v in res["scores"].items()},
        "scores_per_species_r2corr": {k: v["per_species_r2corr"]
                                      for k, v in res["scores"].items()},
        "pvalues": res["pvalues"],
    }
    with open(os.path.join(data_dir, f"ablation_{tag}.json"), "w", encoding="utf-8") as fh:
        json.dump(ablation, fh, indent=2)

    frames = []
    for unit, df in res["importances"].items():
        d = df[["feature", "importance"]].copy()
        d.insert(0, "unit", unit)
        frames.append(d)
    if frames:
        pd.concat(frames, ignore_index=True).to_csv(
            os.path.join(data_dir, f"importance_{tag}.csv"), index=False)

    # tidy ablation table
    rows = []
    for cfg in res["configs"]:
        s = res["scores"][cfg["name"]]
        row = {"config": cfg["name"], "r2_mean": s["mean"], "r2_point": s["point"],
               "r2_lo": s["lo"], "r2_hi": s["hi"],
               "p_vs_all": res["pvalues"].get(cfg["name"], np.nan)}
        for sp, v in s["per_species"].items():
            row[f"r2_{sp}"] = v
        for sp, v in s.get("per_species_r2corr", {}).items():
            row[f"r2corr_{sp}"] = v
        rows.append(row)
    pd.DataFrame(rows).to_csv(os.path.join(out_dir, f"ablation_{tag}.tsv"),
                              sep="\t", index=False)
    return data_dir


def save_json(res_by_mode: Dict[str, dict], out_dir: str, model_name: str) -> None:
    payload = {"model": model_name, "modes": {}}
    for mode, res in res_by_mode.items():
        payload["modes"][mode] = {
            "pooled_metrics": res["pooled_metrics"],
            "scores": {k: {kk: vv for kk, vv in v.items()
                           if kk not in ("per_species", "per_species_r2corr")}
                       for k, v in res["scores"].items()},
            "scores_per_species": {k: v["per_species"] for k, v in res["scores"].items()},
            "scores_per_species_r2corr": {k: v["per_species_r2corr"]
                                          for k, v in res["scores"].items()},
            "pvalues_vs_all": res["pvalues"],
            "n_features": res["n_features"],
        }
    with open(os.path.join(out_dir, "analysis_metrics.json"), "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)


def write_markdown(res_by_mode: Dict[str, dict], out_dir: str, model_name: str) -> None:
    lines = [f"# PhytoTE_ML analysis results", "", f"Model: **{model_name}**", ""]
    for mode, res in res_by_mode.items():
        label = "species-agnostic" if mode == "agnostic" else "per-species"
        pm = res["pooled_metrics"]
        sp_cols = list(FG.SPECIES_ORDER)
        lines += [f"## {label}", "",
                  f"Pooled test: R²={pm['r2']:.3f}, Pearson={pm['pearson']:.3f}, "
                  f"Spearman={pm['spearman']:.3f}, RMSE={pm['rmse']:.3f}", "",
                  "| config | R² (mean) | 95% CI | p vs All | "
                  + " | ".join(sp_cols) + " |",
                  "| --- | --- | --- | --- | " + " | ".join(["---"] * len(sp_cols)) + " |"]
        for cfg in res["configs"]:
            s = res["scores"][cfg["name"]]
            pv = res["pvalues"].get(cfg["name"])
            pstr = "-" if pv is None else (f"{pv:.1e}")
            ps = s["per_species"]
            cells = " | ".join(f"{ps.get(sp, float('nan')):.3f}" for sp in sp_cols)
            lines.append(
                f"| {cfg['name']} | {s['mean']:.3f} | "
                f"[{s['lo']:.3f}, {s['hi']:.3f}] | {pstr} | {cells} |"
            )
        lines.append("")
    with open(os.path.join(out_dir, "summary.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines))


# --------------------------------------------------------------------------- #
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Feature-set ablation + figures")
    p.add_argument("--data", default="../PhytoTE/data/te_combined.tsv")
    p.add_argument("--out_dir", default="results")
    p.add_argument("--cache_dir", default="runs/.feature_cache")
    p.add_argument("--model", default="hist_gbdt")
    p.add_argument("--modes", nargs="+", default=["agnostic", "per_species"],
                   choices=["agnostic", "per_species"])
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--n_jobs", type=int, default=-1)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)

    df = D.resolve_splits(D.load_table(args.data, for_training=True), seed=args.seed)
    # Data-level merge: pool the two rice subspecies (japonica + indica) into
    # one *O. sativa* group before training/ablation.
    df["species"] = df["species"].replace({"osaind": "osa"})
    base = D.build_base_features(df, cache_dir=args.cache_dir)
    X, names, info = D.build_design(df, base, use_reference=True)
    print(f"[analyze] rows={len(df)} features={X.shape[1]} model={args.model}")

    res_by_mode = {}
    for mode in args.modes:
        res = run_mode(mode, df, X, names, args.model, args.seed, args.n_jobs)
        save_plot_data(res, args.out_dir)
        FG.render_mode(res, args.out_dir)
        res_by_mode[mode] = res

    with open(os.path.join(args.out_dir, "data", "meta.json"), "w", encoding="utf-8") as fh:
        json.dump({"model": args.model, "modes": args.modes,
                   "species_order": FG.SPECIES_ORDER,
                   "species_label": FG.SPECIES_LABEL}, fh, indent=2)

    save_json(res_by_mode, args.out_dir, args.model)
    write_markdown(res_by_mode, args.out_dir, args.model)
    print(f"\n[analyze] results in {args.out_dir}")


if __name__ == "__main__":
    main()
