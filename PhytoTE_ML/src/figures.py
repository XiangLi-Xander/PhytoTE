"""Figure generation for PhytoTE_ML (Arial, unified font size, 600 dpi TIFF).

Every small panel can be drawn on its own:
  scatter_<tag>_<species>.tiff   -- one density scatter per species / combined
  ablation_<tag>_score.tiff      -- R^2 panel of the feature-set ablation
  ablation_<tag>_dots.tiff       -- dot matrix of which feature sets are included
  importance_<tag>_<unit>.tiff   -- permutation importance bars

Combined versions are also written (fig1_/fig2_/fig3_) for convenience.
The drawing inputs are saved by ``analyze.py`` into ``<out_dir>/data`` and can be
re-rendered without retraining via ``python -m src.make_figures``.
"""
from __future__ import annotations

import json
import os
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .feature_groups import GROUP_COLORS, GROUP_ORDER

# --------------------------------------------------------------------------- #
# global style: Arial + a single unified font size for every text element
# --------------------------------------------------------------------------- #
FONTSIZE = 12  # unified point size for titles, labels, ticks and legends
# Phylogenetic order: dicots -> monocots -> green alga.  The two rice
# subspecies are pooled into a single *O. sativa* group (data-level merge).
SPECIES_ORDER = ["ath", "bna", "gmx", "sly", "osa", "sbi", "zma", "tae", "cre"]
SPECIES_LABEL = {"ath": "A. thaliana", "bna": "B. napus", "gmx": "G. max",
                 "sly": "S. lycopersicum", "osa": "O. sativa",
                 "sbi": "S. bicolor", "zma": "Z. mays",
                 "tae": "T. aestivum", "cre": "C. reinhardtii"}
SPECIES_COLOR = {"ath": "#0072b2", "bna": "#8c564b", "gmx": "#17becf",
                 "sly": "#56b4e9", "osa": "#e69f00",
                 "sbi": "#b8860b", "zma": "#cc79a7", "tae": "#7f7f7f",
                 "cre": "#009e73", "all": "#22384f"}


def setup_style() -> None:
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
        "font.size": FONTSIZE,
        "axes.titlesize": FONTSIZE,
        "axes.labelsize": FONTSIZE,
        "xtick.labelsize": FONTSIZE,
        "ytick.labelsize": FONTSIZE,
        "legend.fontsize": FONTSIZE,
        "figure.titlesize": FONTSIZE,
        "mathtext.fontset": "custom",
        "mathtext.rm": "Arial",
        "mathtext.it": "Arial:italic",
        "mathtext.bf": "Arial:bold",
        "axes.linewidth": 0.8,
        "xtick.major.width": 0.8,
        "ytick.major.width": 0.8,
        "savefig.dpi": 600,
        "figure.dpi": 150,
    })


setup_style()


# --------------------------------------------------------------------------- #
# statistics helpers
# --------------------------------------------------------------------------- #
def _r2(y, p) -> float:
    y, p = np.asarray(y, float), np.asarray(p, float)
    ss_res = ((y - p) ** 2).sum()
    ss_tot = ((y - y.mean()) ** 2).sum()
    return float(1 - ss_res / ss_tot) if ss_tot > 0 else 0.0


def _pearson(y, p) -> float:
    y, p = np.asarray(y, float), np.asarray(p, float)
    y, p = y - y.mean(), p - p.mean()
    d = np.sqrt((y * y).sum() * (p * p).sum())
    return float((y * p).sum() / d) if d > 0 else 0.0


def _rank(a) -> np.ndarray:
    a = np.asarray(a, float)
    order = np.argsort(a, kind="mergesort")
    ranks = np.empty(len(a), float)
    sa = a[order]
    i = 0
    while i < len(a):
        j = i
        while j + 1 < len(a) and sa[j + 1] == sa[i]:
            j += 1
        ranks[order[i : j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    return ranks


def _spearman(y, p) -> float:
    return _pearson(_rank(y), _rank(p))


# --------------------------------------------------------------------------- #
# save helpers
# --------------------------------------------------------------------------- #
def save_fig(fig, path_noext: str) -> None:
    fig.savefig(path_noext + ".tiff", dpi=600, bbox_inches="tight")
    plt.close(fig)
    print(f"[figure] {path_noext}.tiff")


# --------------------------------------------------------------------------- #
# single-panel drawers
# --------------------------------------------------------------------------- #
def draw_scatter_panel(y: np.ndarray, p: np.ndarray, title: str):
    fig, ax = plt.subplots(figsize=(2.7, 3.0))
    hb = ax.hexbin(p, y, gridsize=55, bins="log", cmap="jet", mincnt=1, linewidths=0)
    lo = float(min(y.min(), p.min()))
    hi = float(max(y.max(), p.max()))
    ax.plot([lo, hi], [lo, hi], color="0.2", lw=0.8, ls="--", zorder=5)
    ax.set_title(title)
    ax.set_xlabel("Predicted TE (log$_2$)")
    ax.set_ylabel("Measured TE (log$_2$)")
    ax.text(
        0.03, 0.97,
        f"$R^2$ = {_r2(y, p):.2f}\n$r$ = {_pearson(y, p):.2f}\n$\\rho$ = {_spearman(y, p):.2f}",
        transform=ax.transAxes, va="top", ha="left",
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="0.7", alpha=0.85),
    )
    ax.set_aspect("equal", adjustable="box")
    cbar = fig.colorbar(hb, ax=ax, fraction=0.046, pad=0.03)
    cbar.set_label("count (log)")
    return fig


def draw_scatter_combined(per_species: Dict[str, Tuple[np.ndarray, np.ndarray]], title: str):
    panels = [s for s in SPECIES_ORDER if s in per_species]
    if "all" in per_species:
        panels = panels + ["all"]
    n = len(panels)
    fig, axes = plt.subplots(1, n, figsize=(2.9 * n + 0.4, 3.1), squeeze=False)
    for ax, key in zip(axes[0], panels):
        y, p = per_species[key]
        hb = ax.hexbin(p, y, gridsize=55, bins="log", cmap="jet", mincnt=1, linewidths=0)
        ax.plot([y.min(), y.max()], [y.min(), y.max()], color="0.2", lw=0.8, ls="--", zorder=5)
        ax.set_title(SPECIES_LABEL.get(key, key) if key != "all" else "All species")
        ax.set_xlabel("Predicted TE (log$_2$)")
        ax.set_ylabel("Measured TE (log$_2$)")
        ax.text(
            0.03, 0.97,
            f"$R^2$ = {_r2(y, p):.2f}\n$r$ = {_pearson(y, p):.2f}\n$\\rho$ = {_spearman(y, p):.2f}",
            transform=ax.transAxes, va="top", ha="left",
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="0.7", alpha=0.85),
        )
        ax.set_aspect("equal", adjustable="box")
        cbar = fig.colorbar(hb, ax=ax, fraction=0.046, pad=0.03)
        cbar.set_label("count (log)")
    fig.suptitle(title, y=1.03)
    return fig


def _bracket(ax, x1, x2, y, h, text):
    ax.plot([x1, x1, x2, x2], [y, y + h, y + h, y], color="0.15", lw=0.8)
    ax.text((x1 + x2) / 2, y + h, text, ha="center", va="bottom")


def draw_ablation_score(
    configs: List[dict],
    scores: Dict[str, dict],
    pvalues: Optional[Dict[str, float]],
    show_species: bool,
    title: str,
):
    n_cfg = len(configs)
    xs = np.arange(n_cfg)
    fig, ax = plt.subplots(figsize=(max(9.0, 0.95 * n_cfg + 2.5), 3.6))
    means = np.array([scores[c["name"]]["mean"] for c in configs])
    lo = np.array([scores[c["name"]]["lo"] for c in configs])
    hi = np.array([scores[c["name"]]["hi"] for c in configs])
    ax.errorbar(xs, means, yerr=[means - lo, hi - means], fmt="o", color="k",
                ecolor="k", capsize=2.5, ms=4, lw=1.0, zorder=4)
    if show_species:
        for sp in SPECIES_ORDER:
            vals = [scores[c["name"]]["per_species"].get(sp, np.nan) for c in configs]
            ax.scatter(xs, vals, s=16, color=SPECIES_COLOR[sp], label=SPECIES_LABEL[sp],
                       zorder=5, alpha=0.9)
        ax.legend(loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.02))
    ax.set_ylabel("$R^2$ on held-out test")
    ax.set_title(title)
    top = max(float(hi.max()), float(means.max()))
    span = max(top - float(lo.min()), 0.05)
    if pvalues:
        pairs = []
        all_idx = next(i for i, c in enumerate(configs) if c["name"] == "All")
        for i, c in enumerate(configs):
            if i == all_idx:
                continue
            p = pvalues.get(c["name"], 1.0)
            label = "NS" if p >= 0.05 else (f"{p:.1e}" if p < 0.01 else f"{p:.2f}")
            pairs.append((i, all_idx, label))
        pairs.sort(key=lambda t: -abs(t[0] - t[1]))
        step = 0.07 * span
        y = top + 0.35 * step
        for i, j, label in pairs:
            _bracket(ax, xs[i], xs[j], y, 0.3 * step, label)
            y += step
        ax.set_ylim(top=y + 0.3 * step)
    else:
        ax.set_ylim(top=top + 0.15 * span)
    ax.set_xticks(xs)
    ax.set_xticklabels([c["short"] for c in configs], rotation=35, ha="right")
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    fig.tight_layout()
    return fig


def draw_ablation_dots(configs: List[dict], groups: List[str]):
    fig, ax = plt.subplots(figsize=(max(9.0, 0.95 * len(configs) + 2.5), 2.8))
    for r, g in enumerate(groups):
        yy = len(groups) - 1 - r
        for i, c in enumerate(configs):
            filled = g in c["include"]
            ax.scatter(i, yy, s=60, facecolor="#4d4d4d" if filled else "white",
                       edgecolor="0.4", linewidth=0.8, zorder=3)
    ax.set_yticks(range(len(groups)))
    ax.set_yticklabels(list(reversed(groups)))
    ax.set_ylim(-0.6, len(groups) - 0.4)
    ax.set_xticks(np.arange(len(configs)))
    ax.set_xticklabels([c["short"] for c in configs], rotation=35, ha="right")
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    fig.tight_layout()
    return fig


def draw_ablation(configs, groups, scores, pvalues, show_species, title):
    fig, (ax_s, ax_d) = plt.subplots(
        2, 1, figsize=(max(9.0, 0.95 * len(configs) + 2.5), 6.0),
        gridspec_kw={"height_ratios": [2.3, 1.4]},
    )
    # reuse the single-panel logic by drawing into provided axes is overkill;
    # build a temporary score figure then copy is messy -> inline minimal version
    xs = np.arange(len(configs))
    means = np.array([scores[c["name"]]["mean"] for c in configs])
    lo = np.array([scores[c["name"]]["lo"] for c in configs])
    hi = np.array([scores[c["name"]]["hi"] for c in configs])
    ax_s.errorbar(xs, means, yerr=[means - lo, hi - means], fmt="o", color="k",
                  ecolor="k", capsize=2.5, ms=4, lw=1.0, zorder=4)
    if show_species:
        for sp in SPECIES_ORDER:
            vals = [scores[c["name"]]["per_species"].get(sp, np.nan) for c in configs]
            ax_s.scatter(xs, vals, s=16, color=SPECIES_COLOR[sp], label=SPECIES_LABEL[sp],
                         zorder=5, alpha=0.9)
        ax_s.legend(loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.02))
    ax_s.set_ylabel("$R^2$ on held-out test")
    ax_s.set_title(title)
    top = max(float(hi.max()), float(means.max()))
    span = max(top - float(lo.min()), 0.05)
    if pvalues:
        pairs = []
        all_idx = next(i for i, c in enumerate(configs) if c["name"] == "All")
        for i, c in enumerate(configs):
            if i == all_idx:
                continue
            p = pvalues.get(c["name"], 1.0)
            label = "NS" if p >= 0.05 else (f"{p:.1e}" if p < 0.01 else f"{p:.2f}")
            pairs.append((i, all_idx, label))
        pairs.sort(key=lambda t: -abs(t[0] - t[1]))
        step = 0.07 * span
        y = top + 0.35 * step
        for i, j, label in pairs:
            _bracket(ax_s, xs[i], xs[j], y, 0.3 * step, label)
            y += step
        ax_s.set_ylim(top=y + 0.3 * step)
    else:
        ax_s.set_ylim(top=top + 0.15 * span)

    for r, g in enumerate(groups):
        yy = len(groups) - 1 - r
        for i, c in enumerate(configs):
            filled = g in c["include"]
            ax_d.scatter(i, yy, s=60, facecolor="#4d4d4d" if filled else "white",
                         edgecolor="0.4", linewidth=0.8, zorder=3)
    ax_d.set_yticks(range(len(groups)))
    ax_d.set_yticklabels(list(reversed(groups)))
    ax_d.set_ylim(-0.6, len(groups) - 0.4)
    ax_d.set_xticks(xs)
    ax_d.set_xticklabels([c["short"] for c in configs], rotation=35, ha="right")
    for spine in ("top", "right"):
        ax_d.spines[spine].set_visible(False)
    fig.tight_layout()
    return fig


def _importance_legend(ax, present):
    from matplotlib.lines import Line2D
    handles = [Line2D([0], [0], marker="s", color="none", markerfacecolor=GROUP_COLORS[g],
                      markersize=6, label=g) for g in GROUP_ORDER if g in present]
    ax.legend(handles=handles, loc="lower right", frameon=False)


def draw_importance(df: pd.DataFrame, title: str, top_n: int = 22):
    fig, ax = plt.subplots(figsize=(5.0, 6.0))
    d = df.copy()
    d["importance"] = np.clip(d["importance"].to_numpy(), 0.0, None)
    d = d.sort_values("importance", ascending=False).head(top_n)
    colors = [GROUP_COLORS.get(_feature_group(f), "#7f7f7f") for f in d["feature"]]
    ax.barh(range(len(d)), d["importance"].to_numpy(), color=colors)
    ax.set_yticks(range(len(d)))
    ax.set_yticklabels(d["feature"])
    ax.invert_yaxis()
    ax.set_xlabel("Permutation importance ($\\Delta R^2$)")
    ax.set_title(title)
    _importance_legend(ax, list(dict.fromkeys(_feature_group(f) for f in d["feature"])))
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    fig.tight_layout()
    return fig


def draw_importance_combined(importances: Dict[str, pd.DataFrame], title: str, top_n: int = 22):
    keys = [k for k in SPECIES_ORDER if k in importances]
    def clip(df):
        d = df.copy()
        d["importance"] = np.clip(d["importance"].to_numpy(), 0.0, None)
        return d
    ref = pd.concat([clip(importances[k]).set_index("feature")["importance"] for k in keys],
                    axis=1).mean(axis=1)
    order = ref.sort_values(ascending=False).index[:top_n]
    fig, axes = plt.subplots(1, len(keys), figsize=(4.6 * len(keys), 6.0), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, k in zip(axes, keys):
        d = clip(importances[k]).set_index("feature").reindex(order).fillna(0.0)
        colors = [GROUP_COLORS.get(_feature_group(f), "#7f7f7f") for f in order]
        ax.barh(range(len(order)), d["importance"].to_numpy(), color=colors)
        ax.set_yticks(range(len(order)))
        ax.set_yticklabels(order)
        ax.invert_yaxis()
        ax.set_title(SPECIES_LABEL.get(k, k))
        ax.set_xlabel("Permutation importance ($\\Delta R^2$)")
    _importance_legend(axes[-1], list(dict.fromkeys(_feature_group(f) for f in order)))
    fig.suptitle(title, y=1.02)
    return fig


def _feature_group(name: str) -> str:
    from .feature_groups import group_of
    return group_of(name)


# --------------------------------------------------------------------------- #
# render one mode (from an in-memory result dict)
# --------------------------------------------------------------------------- #
def mode_tag(mode: str) -> str:
    return "species_agnostic" if mode == "agnostic" else "per_species"


def render_mode(res: dict, out_dir: str) -> None:
    mode = res["mode"]
    tag = mode_tag(mode)
    label = "species-agnostic (one model, all species)" if mode == "agnostic" \
        else "per-species (one model per species)"

    # --- figure 1: one scatter per panel + combined -------------------------
    scatter = res["scatter"]
    for key, (y, p) in scatter.items():
        name = "all" if key == "all" else key
        title = "All species" if key == "all" else SPECIES_LABEL.get(key, key)
        save_fig(draw_scatter_panel(y, p, title),
                 os.path.join(out_dir, f"scatter_{tag}_{name}"))
    save_fig(draw_scatter_combined(scatter, f"Predicted vs measured TE — {label}"),
             os.path.join(out_dir, f"fig1_scatter_{tag}"))

    # --- figure 2: score panel + dot matrix + combined ----------------------
    configs, groups = res["configs"], res["groups"]
    scores, pvalues = res["scores"], res["pvalues"]
    show_species = mode != "agnostic"
    save_fig(draw_ablation_score(configs, scores, pvalues, show_species,
                                 f"Feature-set ablation ({res.get('model', 'model')}) — {label}"),
             os.path.join(out_dir, f"ablation_{tag}_score"))
    save_fig(draw_ablation_dots(configs, groups),
             os.path.join(out_dir, f"ablation_{tag}_dots"))
    save_fig(draw_ablation(configs, groups, scores, pvalues, show_species,
                           f"Feature-set ablation — {label}"),
             os.path.join(out_dir, f"fig2_ablation_{tag}"))

    # --- figure 3: importance per unit + combined ---------------------------
    importances = res["importances"]
    for unit, df in importances.items():
        t = "All species" if unit == "all" else SPECIES_LABEL.get(unit, unit)
        save_fig(draw_importance(df, f"Feature importance — {t}"),
                 os.path.join(out_dir, f"importance_{tag}_{unit}"))
    if mode != "agnostic" and len(importances) > 1:
        save_fig(draw_importance_combined(importances,
                 f"Feature importance — {label}"),
                 os.path.join(out_dir, f"fig3_importance_{tag}"))
    elif importances:
        unit = next(iter(importances))
        save_fig(draw_importance(next(iter(importances.values())),
                 f"Feature importance ({res.get('model', 'model')}) — {label}"),
                 os.path.join(out_dir, f"fig3_importance_{tag}"))


def load_mode(data_dir: str, mode: str) -> dict:
    """Reconstruct an in-memory result dict from saved drawing inputs."""
    tag = mode_tag(mode)
    z = np.load(os.path.join(data_dir, f"scatter_{tag}.npz"), allow_pickle=True)
    scatter = {}
    for k in z.files:
        if k.startswith("y_"):
            key = k[2:]
            scatter[key] = (z[f"y_{key}"], z[f"p_{key}"])
    with open(os.path.join(data_dir, f"ablation_{tag}.json"), "r", encoding="utf-8") as fh:
        ab = json.load(fh)
    scores = ab["scores"]
    for k, ps in ab.get("scores_per_species", {}).items():
        scores.setdefault(k, {})["per_species"] = ps
    imp = pd.read_csv(os.path.join(data_dir, f"importance_{tag}.csv"))
    importances = {u: g[["feature", "importance"]].reset_index(drop=True)
                   for u, g in imp.groupby("unit")}
    with open(os.path.join(data_dir, "meta.json"), "r", encoding="utf-8") as fh:
        meta = json.load(fh)
    return {
        "mode": mode, "model": meta.get("model", "model"),
        "scatter": scatter,
        "configs": [{"name": c["name"], "short": c["short"], "include": set(c["include"])}
                    for c in ab["configs"]],
        "groups": ab["groups"], "scores": scores, "pvalues": ab["pvalues"],
        "importances": importances,
    }
