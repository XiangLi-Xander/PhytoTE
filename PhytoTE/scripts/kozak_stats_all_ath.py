#!/usr/bin/env python
"""Gene-level Kozak statistics for the all-Arabidopsis run.

Only numpy/pandas/scipy are used (no statsmodels), so it runs in the main
`mrnabert` environment.  Output columns match the earlier
`figures/scripts/fig5_kozak_anova.py` tables.
"""
from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd
from scipy import stats


GROUPS = ["5UTR_Kozak", "5UTR_distal", "CDS_Kozak", "CDS_distal"]
LABELS = {
    "5UTR_Kozak": "5′UTR Kozak (−6…−1)",
    "5UTR_distal": "5′UTR distal (−10…−7)",
    "CDS_Kozak": "CDS Kozak (+4…+6)",
    "CDS_distal": "CDS distal (+7…+10)",
}


def group_of(pos: int) -> str:
    if -6 <= pos <= -1:
        return "5UTR_Kozak"
    if -10 <= pos <= -7:
        return "5UTR_distal"
    if 4 <= pos <= 6:
        return "CDS_Kozak"
    if 7 <= pos <= 10:
        return "CDS_distal"
    raise ValueError(pos)


def gg_epsilon(wide: pd.DataFrame) -> float:
    k = wide.shape[1]
    s = np.cov(wide.to_numpy(float), rowvar=False)
    c = np.zeros((k - 1, k))
    for i in range(k - 1):
        c[i, i] = 1.0
        c[i, i + 1] = -1.0
    c /= np.linalg.norm(c, axis=1, keepdims=True)
    m = c @ s @ c.T
    return float(np.trace(m) ** 2 / ((k - 1) * np.trace(m @ m)))


def fmt_p(p: float) -> str:
    if p < 1e-3:
        return f"{p:.2e}"
    if p < 0.01:
        return f"{p:.4f}"
    return f"{p:.3f}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    d = pd.read_csv(args.input, sep="\t", usecols=["gene", "position", "delta_te"])
    d["abs_delta"] = d["delta_te"].abs()
    d["group"] = d["position"].astype(int).map(group_of)
    wide = (d.groupby(["gene", "group"])["abs_delta"].mean()
            .unstack().reindex(columns=GROUPS).dropna())

    # group summary
    rows = []
    for g in GROUPS:
        x = wide[g].to_numpy(float)
        rows.append({"group": g, "group_label": LABELS[g], "count": len(x),
                     "mean": float(x.mean()), "std": float(x.std(ddof=1)),
                     "median": float(np.median(x))})
    gs = pd.DataFrame(rows)
    gs.to_csv(os.path.join(args.out_dir, "kozak_anova_group_summary.tsv"),
              sep="\t", index=False)

    # one-way RM ANOVA
    X = wide[GROUPS].to_numpy(float)
    n, k = X.shape
    grand = X.mean()
    subj = X.mean(axis=1)
    cond = X.mean(axis=0)
    ss_b = n * np.sum((cond - grand) ** 2)
    ss_e = np.sum((X - subj[:, None] - cond[None, :] + grand) ** 2)
    df1, df2 = k - 1, (n - 1) * (k - 1)
    F = (ss_b / df1) / (ss_e / df2)
    p = float(stats.f.sf(F, df1, df2))
    eta2 = float(ss_b / (ss_b + ss_e))
    eps = gg_epsilon(wide[GROUPS])
    p_gg = float(stats.f.sf(F, df1 * eps, df2 * eps))

    # 2 x 2 interaction: (5UTR_Kozak - 5UTR_distal) - (CDS_Kozak - CDS_distal)
    diff = ((wide["5UTR_Kozak"] - wide["5UTR_distal"])
            - (wide["CDS_Kozak"] - wide["CDS_distal"]))
    t_int, p_int = stats.ttest_1samp(diff, 0.0)
    F_int = float(t_int ** 2)
    eta2_int = float(t_int ** 2 / (t_int ** 2 + (n - 1)))

    om = pd.DataFrame([
        {"test": "one-way RM ANOVA", "effect": "group", "F": float(F),
         "df1": float(df1), "df2": float(df2), "p": p, "p_GG": p_gg,
         "GG_epsilon": eps, "partial_eta2": eta2},
        {"test": "two-way RM ANOVA", "effect": "region:kozak", "F": F_int,
         "df1": 1.0, "df2": float(n - 1), "p": float(p_int), "p_GG": np.nan,
         "GG_epsilon": np.nan, "partial_eta2": eta2_int},
    ])
    om.to_csv(os.path.join(args.out_dir, "kozak_anova_omnibus.tsv"),
              sep="\t", index=False)

    # planned paired contrasts
    contrasts = [
        ("5′UTR Kozak (−6…−1) vs 5′UTR distal (−10…−7)",
         "5UTR_Kozak", "5UTR_distal"),
        ("CDS Kozak (+4…+6) vs CDS distal (+7…+10)",
         "CDS_Kozak", "CDS_distal"),
        ("5′UTR Kozak (−6…−1) vs CDS Kozak (+4…+6)",
         "5UTR_Kozak", "CDS_Kozak"),
        ("5′UTR distal (−10…−7) vs CDS distal (+7…+10)",
         "5UTR_distal", "CDS_distal"),
    ]
    raw_rows = []
    for label, a, b in contrasts:
        x, y = wide[a].to_numpy(float), wide[b].to_numpy(float)
        diff = x - y
        t, p_t = stats.ttest_rel(x, y)
        try:
            w, p_w = stats.wilcoxon(x, y)
        except ValueError:
            w, p_w = np.nan, np.nan
        se = diff.std(ddof=1) / np.sqrt(len(diff))
        tcrit = stats.t.ppf(0.975, len(diff) - 1)
        raw_rows.append({
            "contrast": label, "mean_a": float(x.mean()), "mean_b": float(y.mean()),
            "difference": float(diff.mean()),
            "ci95_low": float(diff.mean() - tcrit * se),
            "ci95_high": float(diff.mean() + tcrit * se),
            "t": float(t), "p_t": float(p_t),
            "cohen_dz": float(diff.mean() / diff.std(ddof=1)),
            "wilcoxon_W": float(w), "p_wilcoxon": float(p_w),
        })
    ph = pd.DataFrame(raw_rows)
    # Holm correction across the four planned contrasts
    order = np.argsort(ph["p_t"].to_numpy())
    m = len(ph)
    p_holm = np.empty(m)
    prev = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, (m - rank) * ph["p_t"].iloc[idx])
        prev = max(prev, val)
        p_holm[idx] = prev
    ph["p_t_holm"] = p_holm
    order_w = np.argsort(ph["p_wilcoxon"].to_numpy())
    p_wh = np.empty(m)
    prev = 0.0
    for rank, idx in enumerate(order_w):
        val = min(1.0, (m - rank) * ph["p_wilcoxon"].iloc[idx])
        prev = max(prev, val)
        p_wh[idx] = prev
    ph["p_wilcoxon_holm"] = p_wh
    ph.to_csv(os.path.join(args.out_dir, "kozak_anova_posthoc.tsv"),
              sep="\t", index=False)

    # overall canonical vs distal (gene-level mean of the two regions)
    koz = wide[["5UTR_Kozak", "CDS_Kozak"]].mean(axis=1)
    dis = wide[["5UTR_distal", "CDS_distal"]].mean(axis=1)
    t_all, p_all = stats.ttest_rel(koz, dis)
    w_all, pw_all = stats.wilcoxon(koz, dis)
    dz_all = (koz - dis).mean() / (koz - dis).std(ddof=1)
    ci_low, ci_high = stats.t.interval(0.95, len(koz) - 1,
                                       loc=(koz - dis).mean(),
                                       scale=stats.sem(koz - dis))

    lines = [
        "# Fig 5B - Kozak statistics (all Arabidopsis genes)", "",
        f"Genes: n = {n}", "",
        "| group | mean | SD | median |", "|---|---:|---:|---:|",
    ]
    for _, r in gs.iterrows():
        lines.append(f"| {r['group_label']} | {r['mean']:.4f} | {r['std']:.4f} | {r['median']:.4f} |")
    lines += [
        "", "## One-way RM ANOVA", "",
        f"- F({df1}, {df2}) = {F:.2f}, p = {fmt_p(p)}",
        f"- Greenhouse-Geisser epsilon = {eps:.3f}; corrected p = {fmt_p(p_gg)}",
        f"- partial eta^2 = {eta2:.3f}",
        "", "## Region x Kozak interaction", "",
        f"- F(1, {n-1}) = {F_int:.2f}, p = {fmt_p(p_int)}, partial eta^2 = {eta2_int:.3f}",
        "", "## Planned paired contrasts (Holm)", "",
        "| contrast | difference | 95% CI | t | p (Holm) | dz | Wilcoxon p (Holm) |",
        "|---|---:|---|---:|---:|---:|---:|",
    ]
    for _, r in ph.iterrows():
        lines.append(
            f"| {r['contrast']} | {r['difference']:+.4f} | "
            f"[{r['ci95_low']:+.4f}, {r['ci95_high']:+.4f}] | {r['t']:.2f} | "
            f"{fmt_p(r['p_t_holm'])} | {r['cohen_dz']:.2f} | {fmt_p(r['p_wilcoxon_holm'])} |")
    lines += [
        "", "## Overall canonical vs distal", "",
        f"- Kozak mean = {koz.mean():.4f}; distal mean = {dis.mean():.4f}",
        f"- difference = {(koz-dis).mean():+.4f} (95% CI {ci_low:+.4f} to {ci_high:+.4f})",
        f"- t({len(koz)-1}) = {t_all:.2f}, p = {fmt_p(p_all)}, dz = {dz_all:.2f}",
        f"- Wilcoxon p = {fmt_p(pw_all)}",
    ]
    with open(os.path.join(args.out_dir, "kozak_anova_report.md"), "w",
              encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")

    print(f"[kozak-stats] n={n}; F({df1},{df2})={F:.2f}, p={p:.3g}, GG p={p_gg:.3g}; "
          f"interaction p={p_int:.3g}; 5UTR Holm p={ph.iloc[0]['p_t_holm']:.3g}; "
          f"CDS Holm p={ph.iloc[1]['p_t_holm']:.3g}")


if __name__ == "__main__":
    main()
