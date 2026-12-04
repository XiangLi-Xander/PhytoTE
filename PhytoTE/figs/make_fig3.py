"""Matrix-work Fig 3 suite.

Same panels/style as ``PhytoTE_paper/figures/scripts/fig3_panel_suite.py`` but
driven by the *matrix* model runs in ``PhytoTE/runs`` (plus the RiboNN
baseline).  Reads each run's test predictions and writes publication TIFFs into
the Fig-3 output directory.

Prediction sources per run (first found):
    runs/<run>/report/pred_test_long.tsv   (tx_id, pair_id, species, pred, TE)
    runs/<run>/pred_test.tsv               (tx_id, TE, predicted_TE[, species])
    runs/<run>/predictions_test.tsv

    python figs/make_fig3.py                     # all panels
    python figs/make_fig3.py --only scatter,perspecies
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG_PKG = os.environ.get(
    "PHYTOTE_FIG_PKG",
    os.environ.get("PHYTOTE_FIG_PKG", os.path.join(PROJECT_ROOT, "figures")),
)
sys.path.insert(0, FIG_PKG)
from plotting import figures as FG  # noqa: E402
P = FG.P

DEFAULT_OUT = os.path.join(FIG_PKG, "fig3_mrnabert_te")
PHYTOTE_RUNS = os.path.join(os.path.dirname(PROJECT_ROOT), "PhytoTE", "runs")
RUNS_DIR = os.path.join(PROJECT_ROOT, "runs")

# run registry: name -> label, color, group
MAIN = "final_main_markers"
RUNS = [
    (MAIN, "PhytoTE + markers", FG.MODEL_COLOR["main"], "main"),
    ("ablate_context", "- context tower", FG.MODEL_COLOR["context"], "ablation"),
    ("ablate_abundance", "abundance-only context", FG.MODEL_COLOR["abundance"], "ablation"),
    ("ablate_expression", "- expression (abundance)", P["green"], "ablation"),
    ("ablate_markers", "- markers (condition)", P["purple"], "ablation"),
    ("ablate_sequence", "- mRNA sequence (abundance only)", P["sky"], "ablation"),
    ("ribonn_trained", "RiboNN (sequence-only)", FG.MODEL_COLOR["ribonn"], "baseline"),
]
ABLATIONS = []  # filled automatically if present
GENE_LEVEL = False  # set by --gene-level: aggregate test gene x condition rows per gene

# Short x-axis labels for the B1/B2 model-comparison panels (the long registry
# labels above are still used in tables/legends).
SHORT_LABEL = {
    "PhytoTE + markers": "PhytoTE",
    "- context tower": "\u2212 Context tower",
    "abundance-only context": "\u2212 mRNA-derived features",
    "- expression (abundance)": "\u2212 RNA-seq TPM",
    "- markers (condition)": "\u2212 Translation marker branch",
    "- mRNA sequence (abundance only)": "\u2212 Sequence tower",
    "RiboNN (sequence-only)": "RiboNN",
}

CMP_FS = (16.0 / 2.54, 9.0 / 2.54)
# B1/B2 share one fixed axes rectangle (fractions of the CMP_FS canvas) so both
# panels print with exactly the same x-axis length.  tight_layout() alone does
# not guarantee this: legend space is reserved per panel, and B2's longer legend
# labels ("Spearman"/"Pearson") shrink its axes relative to B1's.
CMP_RECT = dict(left=0.1652, right=0.7704, bottom=0.3782, top=0.8919)
SCATTER_FS = (8.5 * 0.9 / 2.54, 7.0 * 0.9 / 2.54)
C_BOX_FS = FG.FONTSIZE - 2
LIM = (-5.0, 5.0)
# Fixed geometry for every C1 per-species panel: a square axes box (x- and
# y-axis physically the same length) with identical size across panels.  This
# cannot be left to tight_layout(): it resizes the axes slightly depending on
# the width of the italic species title (e.g. 1.414 vs 1.401 in).
C1_AX_RECT = [0.2407, 0.2752, 0.4696, 0.5702]   # left, bottom, width, height
C1_CB_RECT = [0.7282, 0.2752, 0.0275, 0.5702]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default=DEFAULT_OUT)
    p.add_argument("--main", default=MAIN, help="main run directory name under runs/")
    p.add_argument("--only", default="all",
                   help="comma list of: scatter,perspecies,training,tables,comparison,supp,finetune")
    p.add_argument("--gene-level", action="store_true",
                   help="aggregate test (gene, condition) rows to one value per gene (n=34,057)")
    return p.parse_args()


# --------------------------------------------------------------------------- #
# data loading
# --------------------------------------------------------------------------- #
def _run_dir(run):
    for root in (RUNS_DIR, PHYTOTE_RUNS):
        d = os.path.join(root, run)
        if os.path.isdir(d):
            return d
    return None


def load_preds(run):
    d = _run_dir(run)
    if d is None:
        return None
    long = os.path.join(d, "report", "pred_test_long.tsv")
    if os.path.exists(long):
        df = pd.read_csv(long, sep="\t")
        out = pd.DataFrame({"tx_id": df["tx_id"],
                            "species": df["species"],
                            "TE": pd.to_numeric(df["TE"], errors="coerce"),
                            "predicted_TE": pd.to_numeric(df["pred"], errors="coerce")})
        out = out.dropna(subset=["TE", "predicted_TE"])
        if GENE_LEVEL:
            split = df.loc[out.index, "split"] if "split" in df.columns else None
            if split is not None:
                out = out.loc[split == "test"]
            out = (out.groupby(["tx_id", "species"], as_index=False)
                      .agg(TE=("TE", "mean"), predicted_TE=("predicted_TE", "mean")))
            # Pool the two rice subspecies into one O. sativa group for figures.
            out["species"] = out["species"].replace({"osaind": "osa"})
        return out[["species", "TE", "predicted_TE"]] if not GENE_LEVEL else out[["tx_id", "species", "TE", "predicted_TE"]]
    for name in ("pred_test.tsv", "predictions_test.tsv"):
        path = os.path.join(d, name)
        if os.path.exists(path):
            df = pd.read_csv(path, sep="\t")
            if "predicted_TE" not in df.columns and "pred" in df.columns:
                df = df.rename(columns={"pred": "predicted_TE"})
            if "species" not in df.columns:
                df["species"] = "unknown"
            return df[["species", "TE", "predicted_TE"]].dropna()
    return None


def _metrics(y, p):
    y = np.asarray(y, float); p = np.asarray(p, float)
    return dict(n=int(len(y)), pearson=FG._pearson(y, p), spearman=FG._spearman(y, p),
                r2=FG._r2(y, p), mse=float(((y - p) ** 2).mean()),
                rmse=float(np.sqrt(((y - p) ** 2).mean())),
                mae=float(np.abs(y - p).mean()))


def read_metrics(run):
    if GENE_LEVEL:
        yp = load_preds(run)
        return None if yp is None else _metrics(yp["TE"], yp["predicted_TE"])
    d = _run_dir(run)
    if d is None:
        return None
    for f in ("test_metrics.json", "metrics_test.json"):
        p = os.path.join(d, f)
        if os.path.exists(p):
            return json.load(open(p))
    yp = load_preds(run)
    return None if yp is None else _metrics(yp["TE"], yp["predicted_TE"])


def read_metrics_last(run):
    """Metrics for the final (last.pt) weights of a run, if it saved them."""
    d = _run_dir(run)
    p = os.path.join(d, "test_metrics_last.json") if d else None
    return json.load(open(p)) if p and os.path.exists(p) else None


def read_history(run):
    d = _run_dir(run)
    p = os.path.join(d, "history.json") if d else None
    return json.load(open(p)) if p and os.path.exists(p) else None


# --------------------------------------------------------------------------- #
# helpers (fig3 style)
# --------------------------------------------------------------------------- #
def save(fig, name, out, tight=True):
    if not name.endswith(".tiff"):
        name += ".tiff"
    FG.save_fig(fig, os.path.join(out, name[:-5]), tight=tight)


def clean(ax, grid=None):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def metrics_box(ax, m, fontsize=None):
    txt = (f"$\\rho$ = {m['spearman']:.2f}\n"
           f"$r$ = {m['pearson']:.2f}")
    ax.text(0.03, 0.97, txt, transform=ax.transAxes, ha="left", va="top",
            fontsize=fontsize or FG.FONTSIZE,
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="0.75", alpha=0.9), zorder=6)


def hexscatter(ax, y, p, gridsize=55, cmap=FG.SEQ_CMAP, lim=LIM, ylim=None,
               aspect="equal"):
    lo, hi = lim
    ylo, yhi = ylim if ylim is not None else (lo, hi)
    # With equal aspect, scale the y bin count so the hexagons stay regular when
    # the x and y spans differ.  With aspect="auto" on a square axes box, equal
    # x/y bin counts already give regular hexagons on screen.
    if aspect == "equal" and (yhi - ylo) != (hi - lo):
        gx = gridsize[0] if isinstance(gridsize, tuple) else gridsize
        gy = gridsize[1] if isinstance(gridsize, tuple) else gridsize
        gridsize = (gx, int(round(gy * (yhi - ylo) / (hi - lo))))
    hb = ax.hexbin(p, y, gridsize=gridsize, bins="log", cmap=cmap, mincnt=1,
                   linewidths=0, extent=(lo, hi, ylo, yhi))
    ax.plot([lo, hi], [lo, hi], color="0.25", lw=0.9, ls="--", zorder=5)
    ax.set_xlim(lo, hi); ax.set_ylim(ylo, yhi)
    if aspect == "auto":
        # Square axes box without forcing equal data scaling (used when the y
        # span differs from x, e.g. the C2 panel with y = -6..6).
        ax.set_box_aspect(1)
    else:
        ax.set_aspect("equal", adjustable="box")
    return hb


def present_species(df):
    return [s for s in FG.SPECIES_ORDER if s in set(df["species"].dropna().unique())]


# --------------------------------------------------------------------------- #
# panels
# --------------------------------------------------------------------------- #
def panel_scatter(df, out):
    for sp in present_species(df):
        sub = df[df["species"] == sp]
        fig, ax = plt.subplots(figsize=SCATTER_FS)
        hb = hexscatter(ax, sub["TE"], sub["predicted_TE"])
        metrics_box(ax, _metrics(sub["TE"], sub["predicted_TE"]), fontsize=C_BOX_FS)
        ax.set_title(r"$\it{%s}$" % FG.SPECIES_LABEL.get(sp, sp).replace(" ", r"\ "))
        ax.set_xlabel("Predicted log$_2$(TE)"); ax.set_ylabel("Measured log$_2$(TE)")
        cb = fig.colorbar(hb, ax=ax, fraction=0.046, pad=0.03)
        cb.set_label("count (log)")
        clean(ax); fig.tight_layout()
        # Fixed square box: identical x/y axis length in every C1 panel.
        ax.set_position(C1_AX_RECT)
        cb.ax.set_position(C1_CB_RECT)
        save(fig, f"fig3_C1_scatter_{sp}_hexbin", out, tight=False)
    y, p = df["TE"], df["predicted_TE"]
    fig, ax = plt.subplots(figsize=SCATTER_FS)
    # Square axes box exactly like the C1 panels; the y span is larger (12 vs
    # 10), so use aspect="auto" (equal x/y bin counts keep hexagons regular).
    hb = hexscatter(ax, y, p, ylim=(-6, 6), aspect="auto")
    # Extended y range, but keep the original tick labels (-5 ... 5).
    ax.set_yticks([-5, -2.5, 0, 2.5, 5])
    metrics_box(ax, _metrics(y, p), fontsize=C_BOX_FS)
    ax.set_title("All species")
    ax.set_xlabel("Predicted log$_2$(TE)"); ax.set_ylabel("Measured log$_2$(TE)")
    cb = fig.colorbar(hb, ax=ax, fraction=0.046, pad=0.03)
    cb.set_label("count (log)")
    clean(ax); fig.tight_layout()
    # Same square geometry as every C1 panel (x- and y-axis equal length).
    ax.set_position(C1_AX_RECT)
    cb.ax.set_position(C1_CB_RECT)
    save(fig, "fig3_C2_scatter_all_hexbin", out, tight=False)
    scatter_grid(df, out)


def scatter_grid(df, out):
    """C2 + the nine C1 species scatters combined into one 5 x 2 grid.

    Order is C2 first (top-left), then C1 in ``FG.SPECIES_ORDER``.  All cells
    are square (x- and y-axis equal length); one shared colour bar is used with
    a common count scale across panels.  To keep a 5-column row legible, tick
    labels are only drawn on the left column and bottom row (all C1 panels use
    the same -5..5 ticks, so nothing is lost).
    """
    FS = FG.FONTSIZE + 6   # 18 pt for this composite panel
    sps = present_species(df)
    panels = [("all", df)] + [(sp, df[df["species"] == sp]) for sp in sps]
    ncol, nrow = 5, 2
    # Match the combined width of the row above it: A (1983 px) + B1 (1889 px)
    # + B2 (1889 px) at 300 dpi = 5761 px = 19.203 in.
    target_w_in = (1983 + 1889 + 1889) / 300.0
    # Compact layout: small margins and gaps.  The figure height is derived
    # from the square panel width so no extra vertical whitespace is left.
    left, right = 0.060, 0.900
    bottom, top = 0.125, 0.935
    wspace, hspace = 0.060, 0.160
    cell_w = (right - left) * target_w_in / (ncol + (ncol - 1) * wspace)
    fig_h_in = (nrow * cell_w + (nrow - 1) * hspace * cell_w) / (top - bottom)
    fig, axes = plt.subplots(nrow, ncol, figsize=(target_w_in, fig_h_in))
    axes = np.atleast_2d(axes)
    hbs = []
    for i, (ax, (key, sub)) in enumerate(zip(axes.flat, panels)):
        if key == "all":
            hb = hexscatter(ax, sub["TE"], sub["predicted_TE"],
                            ylim=(-6, 6), aspect="auto")
            ax.set_yticks([-5, -2.5, 0, 2.5, 5])
            ax.set_title("All species", pad=3, fontsize=FS)
        else:
            hb = hexscatter(ax, sub["TE"], sub["predicted_TE"])
            ax.set_title(r"$\it{%s}$" % FG.SPECIES_LABEL.get(key, key).replace(" ", r"\ "),
                         pad=3, fontsize=FS)
        # Same tick locations as the standalone C1/C2 panels, so every row and
        # column reads on the same scale.
        ax.set_xticks([-5, 0, 5])
        ax.set_yticks([-5, -2.5, 0, 2.5, 5])
        hbs.append(hb)
        metrics_box(ax, _metrics(sub["TE"], sub["predicted_TE"]), fontsize=FS)
        clean(ax)
        ax.tick_params(labelsize=FS)
        # One set of tick labels for the whole grid (shared ranges).
        if i % ncol != 0:
            ax.tick_params(labelleft=False)
        if i < ncol:
            ax.tick_params(labelbottom=False)
    for ax in axes.flat[len(panels):]:
        ax.axis("off")
    # One shared colour scale / colour bar.
    lo = min(h.get_clim()[0] for h in hbs)
    hi = max(h.get_clim()[1] for h in hbs)
    for h in hbs:
        h.set_clim(lo, hi)
    fig.subplots_adjust(left=left, right=right, bottom=bottom, top=top,
                        wspace=wspace, hspace=hspace)
    fig.text(0.47, 0.020, "Predicted log$_2$(TE)", ha="center", va="bottom",
             fontsize=FS)
    fig.text(0.012, 0.52, "Measured log$_2$(TE)", ha="center", va="center",
             rotation=90, fontsize=FS)
    cax = fig.add_axes([0.912, 0.15, 0.010, 0.70])
    cb = fig.colorbar(hbs[0], cax=cax)
    cb.set_label("count (log)", fontsize=FS)
    cb.ax.tick_params(labelsize=FS)
    save(fig, "fig3_C1_C2_scatter_grid_5x2", out, tight=False)


def panel_perspecies(df, out):
    species = present_species(df)
    rows = [(sp, _metrics(df[df.species == sp]["TE"], df[df.species == sp]["predicted_TE"]))
            for sp in species]
    rows.append(("all", _metrics(df["TE"], df["predicted_TE"])))
    x = np.arange(len(rows))
    keys = [("spearman", "Spearman", P["blue"]), ("pearson", "Pearson", P["green"]),
            ("r2", "$R^2$", P["vermil"])]
    fig, ax = plt.subplots(figsize=(6.2, 3.4))
    w = 0.26
    for i, (k, name, col) in enumerate(keys):
        ax.bar(x + (i - 1) * w, [m[k] for _, m in rows], w, color=col, label=name)
    ax.set_xticks(x)
    ax.set_xticklabels([FG.SPECIES_LABEL.get(s, s) for s, _ in rows], rotation=15, ha="right")
    ax.set_ylabel("Test score"); ax.set_ylim(0, 0.95)
    ax.legend(frameon=False, ncol=3, loc="upper right")
    ax.set_title("PhytoTE + markers - per-species test metrics")
    clean(ax); fig.tight_layout()
    save(fig, "fig3_F1_perspecies_main_metrics", out)

    fig, ax = plt.subplots(figsize=(5.6, 3.4))
    spv = [m["spearman"] for _, m in rows]
    ax.bar(x, spv, 0.6, color=[FG.SPECIES_COLOR.get(s, "#111") for s, _ in rows])
    for xi, (s, m) in zip(x, rows):
        ax.text(xi, m["spearman"] + 0.008, f"{m['spearman']:.3f}\n(n={m['n']:,})",
                ha="center", va="bottom", fontsize=FG.FONTSIZE)
    ax.set_xticks(x)
    ax.set_xticklabels([FG.SPECIES_LABEL.get(s, s) for s, _ in rows], rotation=15, ha="right")
    ax.set_ylabel("Test Spearman"); ax.set_ylim(0, 0.85)
    ax.set_title("PhytoTE + markers - per-species Spearman")
    clean(ax); fig.tight_layout()
    save(fig, "fig3_F2_perspecies_spearman_n", out)


def panel_training(out):
    h = read_history(MAIN)
    if not h:
        print("[fig3] no history for", MAIN); return
    ep = [x["epoch"] for x in h]
    loss = [x.get("train_loss") for x in h]
    raw = [x.get("raw_spearman") for x in h]
    ema = [x.get("ema_spearman") for x in h]
    fig, ax = plt.subplots(figsize=(5.6, 3.6))
    ax.plot(ep, loss, color=P["vermil"], lw=1.8, label="train loss")
    ax.set_xlabel("Epoch"); ax.set_ylabel("Train loss", color=P["vermil"])
    ax.tick_params(axis="y", labelcolor=P["vermil"])
    ax2 = ax.twinx()
    ax2.plot(ep, ema, color=P["ink"], lw=1.8, label="val Spearman (EMA)")
    ax2.plot(ep, raw, color=P["ink"], lw=1.0, ls=":", alpha=0.8, label="val Spearman (raw)")
    ax2.set_ylabel("Validation Spearman", color=P["ink"])
    ax2.tick_params(axis="y", labelcolor=P["ink"])
    handles = [Line2D([0], [0], color=P["vermil"], lw=1.8, label="train loss"),
               Line2D([0], [0], color=P["ink"], lw=1.8, label="val Spearman (EMA)"),
               Line2D([0], [0], color=P["ink"], lw=1.0, ls=":", label="val Spearman (raw)")]
    ax.legend(handles=handles, frameon=False, loc="center right",
              bbox_to_anchor=(1.0, 0.42), fontsize=FG.FONTSIZE)
    ax.set_title("PhytoTE + markers training")
    clean(ax, grid="both"); fig.tight_layout()
    save(fig, "fig3_E1_training_main_dual", out)


def _rows_for_metrics():
    rows = []
    for run, label, color, group in RUNS + ABLATIONS:
        yp = load_preds(run)
        if yp is not None:
            rows.append((run, label, color, group, _metrics(yp["TE"], yp["predicted_TE"])))
    return rows


def _comparison_panel(rows, metrics, ylabel, name, title, out):
    labels = [SHORT_LABEL.get(r[1], r[1]) for r in rows]
    x = np.arange(len(rows)); w = 0.26
    sel = 0
    fig, ax = plt.subplots(figsize=CMP_FS)
    ax.axvspan(sel - 0.5, sel + 0.5, color=P["orange"], alpha=0.15, zorder=0)
    vmax = float(np.nanmax([m.get(k, np.nan) for *_, m in rows for k, _, _ in metrics]))
    top = vmax * 1.5
    for j, (k, lab, col) in enumerate(metrics):
        vals = np.array([m.get(k, np.nan) for *_, m in rows], float)
        ax.bar(x + (j - 1) * w, vals, w, color=col, label=lab, zorder=3)
        for xi, v in zip(x + (j - 1) * w, vals):
            if np.isfinite(v):
                ax.text(xi, v + top * 0.01, f"{v:.2f}", ha="center", va="bottom",
                        rotation=90, fontsize=FG.FONTSIZE)
    ax.set_xticks(x); ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.set_ylabel(ylabel); ax.set_ylim(0, top)
    base_idx = [i for i, r in enumerate(rows) if r[3] == "baseline"]
    if base_idx:
        x0, x1 = min(base_idx) - 0.5, max(base_idx) + 0.5
        ax.plot([x0, x0, x1, x1], [top * 0.885, top * 0.9, top * 0.9, top * 0.885],
                color="0.35", lw=1.0, clip_on=False)
        ax.text((x0 + x1) / 2, top * 0.905, "Baseline", ha="center", va="bottom", color="0.35")
    abl_idx = [i for i, r in enumerate(rows) if r[3] == "ablation"]
    if abl_idx:
        x0, x1 = min(abl_idx) - 0.5, max(abl_idx) + 0.5
        ax.plot([x0, x0, x1, x1], [top * 0.885, top * 0.9, top * 0.9, top * 0.885],
                color="0.35", lw=1.0, clip_on=False)
        ax.text((x0 + x1) / 2, top * 0.905, "Ablation", ha="center", va="bottom", color="0.35")
    ax.annotate("selected", xy=(sel, 0.99), xycoords=("data", "axes fraction"),
                ha="center", va="top", color=P["vermil"], fontweight="bold")
    ax.legend(frameon=False, ncol=1, loc="center left", bbox_to_anchor=(1.02, 0.5),
              handlelength=0.7, handletextpad=0.4, labelspacing=0.3)
    ax.set_title(title); clean(ax)
    # Fixed rectangle (not tight_layout) so B1 and B2 have identical axes width.
    fig.subplots_adjust(**CMP_RECT)
    save(fig, name, out, tight=False)


def panel_comparison(out):
    rows = _rows_for_metrics()
    if len(rows) < 2:
        print("[fig3] comparison needs >=2 runs with predictions"); return
    _comparison_panel(rows, [("mse", "MSE", P["ink"]), ("rmse", "RMSE", P["blue"]),
                             ("mae", "MAE", P["sky"])],
                      "Test error (log$_2$ TE)", "fig3_B1_model_comparison_errors",
                      "Error metrics", out)
    _comparison_panel(rows, [("r2", "$R^2$", P["ink"]), ("spearman", "Spearman", P["sky"]),
                             ("pearson", "Pearson", P["blue"])],
                      "Test score", "fig3_B2_model_comparison_accuracy",
                      "Accuracy metrics", out)


def panel_tables(out):
    rows = _rows_for_metrics()
    cols = ["mae", "mse", "rmse", "r2", "spearman", "pearson"]
    labels = [FG.METRIC_LABEL.get(c, c) for c in cols]
    body = [[r[1]] + [f"{r[4][c]:.3f}" for c in cols] for r in rows]
    header = ["Model"] + labels
    fig, ax = plt.subplots(figsize=(11.0, 0.55 * (len(body) + 2)))
    ax.axis("off")
    tbl = ax.table(cellText=body, colLabels=header, loc="center", cellLoc="center")
    tbl.auto_set_font_size(False); tbl.set_fontsize(FG.FONTSIZE); tbl.scale(1, 1.5)
    for j in range(len(header)):
        tbl[0, j].set_facecolor(P["ink"]); tbl[0, j].set_text_props(color="white", weight="bold")
    for i in range(1, len(body) + 1):
        if i % 2 == 0:
            for j in range(len(header)):
                tbl[i, j].set_facecolor(P["lgray"])
    n = rows[0][4]["n"] if rows else 0
    ax.set_title(f"PhytoTE + markers - test metrics (n = {n:,})", pad=10)
    save(fig, "fig3_G2_summary_table", out)

    full_cols = ["mae", "mse", "rmse", "r2", "spearman", "pearson"]
    fig, ax = plt.subplots(figsize=(11.0, 0.55 * (len(body) + 2)))
    ax.axis("off")
    tbl = ax.table(cellText=[[r[1]] + [f"{r[4][c]:.3f}" for c in full_cols] for r in rows],
                   colLabels=["Model"] + [FG.METRIC_LABEL.get(c, c) for c in full_cols],
                   loc="center", cellLoc="center")
    tbl.auto_set_font_size(False); tbl.set_fontsize(FG.FONTSIZE); tbl.scale(1, 1.5)
    for j in range(len(full_cols) + 1):
        tbl[0, j].set_facecolor(P["ink"]); tbl[0, j].set_text_props(color="white", weight="bold")
    save(fig, "fig3_H1_metrics_table", out)


# --------------------------------------------------------------------------- #
# supplementary panels (sfig3_*)
# --------------------------------------------------------------------------- #
def panel_supp_errors(out):
    """sfig3_S1 — 主模型逐物种（+ all）的 MAE / RMSE / MSE 分组柱。"""
    df = load_preds(MAIN)
    if df is None:
        print("[fig3] no preds for", MAIN); return
    sps = present_species(df) + ["all"]
    rows = []
    for sp in sps:
        sub = df if sp == "all" else df[df["species"] == sp]
        label = "All species" if sp == "all" else FG.SPECIES_LABEL.get(sp, sp)
        rows.append((label, _metrics(sub["TE"], sub["predicted_TE"])))
    keys = [("mae", "MAE", P["blue"]), ("rmse", "RMSE", P["vermil"]), ("mse", "MSE", P["gray"])]
    x = np.arange(len(rows)); w = 0.26
    fig, ax = plt.subplots(figsize=(10.5, 3.4))
    for i, (k, name, col) in enumerate(keys):
        ax.bar(x + (i - 1) * w, [m.get(k, np.nan) for _, m in rows], w, color=col, label=name)
    ax.set_xticks(x)
    ax.set_xticklabels([lab for lab, _ in rows], rotation=30, ha="right")
    ax.set_ylabel("Error (log$_2$ TE)")
    ax.legend(frameon=False, ncol=3, loc="upper left")
    ax.set_title("PhytoTE — MAE / RMSE / MSE")
    clean(ax); fig.tight_layout()
    save(fig, "sfig3_S1_error_metrics", out)


def panel_supp_loss(out):
    """sfig3_S2 — 训练 loss 曲线（主模型 + 五个组件消融）。"""
    order = [RUNS[0]] + [r for r in RUNS if r[3] == "ablation"]
    fig, ax = plt.subplots(figsize=(8.7, 3.6))
    for run, label, color, group in order:
        h = read_history(run)
        if not h:
            continue
        ep = [x["epoch"] for x in h]
        loss = [x.get("train_loss") for x in h]
        lw = 2.0 if run == MAIN else 1.3
        ax.plot(ep, loss, color=color, lw=lw, label=label.split(" (")[0])
    ax.set_xlabel("Epoch"); ax.set_ylabel("Train loss")
    ax.set_title("Training loss")
    ax.legend(frameon=False, fontsize=FG.FONTSIZE, ncol=1,
              loc="center left", bbox_to_anchor=(1.02, 0.5))
    clean(ax); fig.tight_layout()
    save(fig, "sfig3_S2_loss", out)


def panel_supp_finetune(out):
    """sfig3_S4 — frozen main vs fine-tuned best/last: absolute and Δ bars.

    The point of the panel is the *size* of the effect: unfreezing mRNABERT
    improves the test score by only ~0.002 R^2 at the best epoch, and further
    fine-tuning overfits (the last-epoch model is clearly worse).
    """
    main = read_metrics(MAIN)
    best = read_metrics("finetune_main_markers")
    last = read_metrics_last("finetune_main_markers")
    if main is None or best is None or last is None:
        print("[fig3] fine-tune panel needs main + finetune test metrics; skipping")
        return

    metrics = [("r2", "$R^2$"), ("spearman", "Spearman"), ("pearson", "Pearson")]
    models = [
        ("Frozen backbone", main, P["ink"]),
        ("Fine-tune (best, ep 1)", best, P["green"]),
        ("Fine-tune (last, ep 5)", last, P["gray"]),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.9),
                             gridspec_kw={"width_ratios": [1.45, 1.0]})
    x = np.arange(len(metrics))
    legend_handles = []

    # (a) absolute test scores
    ax = axes[0]
    w = 0.26
    vmax = max(m.get(k, np.nan) for _, m, _ in models for k, _ in metrics)
    top = float(vmax) * 1.22
    for i, (label, m, color) in enumerate(models):
        vals = np.array([m.get(k, np.nan) for k, _ in metrics], float)
        bar = ax.bar(x + (i - 1) * w, vals, w, color=color, label=label, zorder=3)
        legend_handles.append(bar)
        for xi, v in zip(x + (i - 1) * w, vals):
            if np.isfinite(v):
                ax.text(xi, v + top * 0.012, f"{v:.3f}", ha="center", va="bottom",
                        rotation=90, fontsize=FG.FONTSIZE - 2)
    ax.set_xticks(x)
    ax.set_xticklabels([lab for _, lab in metrics])
    ax.set_ylabel("Test score")
    ax.set_ylim(0, top)
    ax.set_title("Test accuracy", pad=6)
    clean(ax)

    # (b) delta vs the frozen main model
    ax = axes[1]
    deltas = [
        ("Fine-tune best", best, P["green"]),
        ("Fine-tune last", last, P["gray"]),
    ]
    w = 0.32
    all_deltas = []
    for i, (label, m, color) in enumerate(deltas):
        vals = np.array([m[k] - main[k] for k, _ in metrics], float)
        all_deltas.extend(vals.tolist())
        ax.bar(x + (i - 0.5) * w, vals, w, color=color, label=label, zorder=3)
    span = max(max(abs(v) for v in all_deltas) * 1.35, 0.004)
    ax.axhline(0, color="0.3", lw=0.9, zorder=2)
    for i, (label, m, color) in enumerate(deltas):
        vals = np.array([m[k] - main[k] for k, _ in metrics], float)
        for xi, v in zip(x + (i - 0.5) * w, vals):
            ax.text(xi, v + (span * 0.035 if v >= 0 else -span * 0.035),
                    f"{v:+.3f}", ha="center", va="bottom" if v >= 0 else "top",
                    fontsize=FG.FONTSIZE - 2, color="0.2")
    ax.set_xticks(x)
    ax.set_xticklabels([lab for _, lab in metrics])
    ax.set_ylabel(r"$\Delta$ vs frozen backbone")
    ax.set_ylim(-span, span)
    ax.set_title(r"$\Delta$ vs main", pad=6)
    clean(ax)

    fig.suptitle("Fine-tuning mRNABERT: tiny gain, then overfitting",
                 fontsize=FG.FONTSIZE + 1)
    fig.legend(legend_handles, [label for label, _, _ in models],
               loc="upper center", bbox_to_anchor=(0.5, 0.93), ncol=3,
               frameon=False, fontsize=FG.FONTSIZE - 2,
               handlelength=1.0, handletextpad=0.5, columnspacing=1.5)
    fig.text(0.5, 0.012,
             f"n = {best['n']:,} (cell-level); fine-tune best = epoch 1, early stop = epoch 5",
             ha="center", va="bottom", fontsize=FG.FONTSIZE - 2, color="0.35")
    fig.tight_layout(rect=(0, 0.05, 1, 0.87))
    save(fig, "sfig3_S4_finetune_vs_main", out, tight=False)


def main():
    args = parse_args()
    global MAIN, RUNS, GENE_LEVEL
    GENE_LEVEL = bool(args.gene_level)
    if args.main != MAIN:
        MAIN = args.main
        RUNS[0] = (MAIN, "PhytoTE + markers", FG.MODEL_COLOR["main"], "main")
    out = args.out
    os.makedirs(out, exist_ok=True)
    df = load_preds(MAIN)
    if df is None:
        raise SystemExit(f"no test predictions for '{MAIN}'. Train first, then run "
                         f"`python scripts/report_run.py --run runs/{MAIN}`.")
    want = set(args.only.split(","))
    allp = "all" in want
    if allp or "comparison" in want:
        panel_comparison(out)
    if allp or "scatter" in want:
        panel_scatter(df, out)
    if allp or "perspecies" in want:
        panel_perspecies(df, out)
    if allp or "training" in want:
        panel_training(out)
    if allp or "tables" in want:
        panel_tables(out)
    if allp or "supp" in want:
        panel_supp_errors(out)
        panel_supp_loss(out)
    if allp or "supp" in want or "finetune" in want:
        panel_supp_finetune(out)
    n = len([f for f in os.listdir(out) if f.endswith(".tiff")])
    print(f"[fig3] wrote panels to {out} ({n} TIFFs)")


if __name__ == "__main__":
    main()
