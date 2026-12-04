#!/usr/bin/env bash
# Concatenate the all-Arabidopsis chunks, summarize, run Kozak ANOVA, and
# regenerate Fig 5A-C with the all-gene data.
set -eu
cd "$(dirname "$0")/.."
PY="${PY:-python}"
PY2=/opt/conda/bin/python   # statsmodels + plotting stack
PAPER="${PAPER:-figures}"
BASE=runs/fig5_all_ath
SEQ="$PAPER/figures/fig5_arabidopsis_seq_abundance/sequence"

echo "[finalize] concatenating chunks $(date -Is)"

"$PY" - <<'PY'
import glob, os, pandas as pd
base = "runs/fig5_all_ath"

# codon
files = sorted(glob.glob(f"{base}/codon/chunk_*/scan.tsv"))
d = pd.concat([pd.read_csv(f, sep="\t") for f in files], ignore_index=True)
d.to_csv(f"{base}/codon/scan.tsv", sep="\t", index=False)
print("codon rows", len(d), "genes", d["gene"].nunique())

# region
files = sorted(glob.glob(f"{base}/region/chunk_*/region_partition_raw.tsv"))
d = pd.concat([pd.read_csv(f, sep="\t") for f in files], ignore_index=True)
d.to_csv(f"{base}/region/region_partition_raw.tsv", sep="\t", index=False)
print("region rows", len(d), "genes", d["gene"].nunique())

# kozak: all 13 positions
files = sorted(glob.glob(f"{base}/koz/chunk_*/all_positions.tsv"))
d = pd.concat([pd.read_csv(f, sep="\t") for f in files], ignore_index=True)
os.makedirs(f"{base}/kozak/panels", exist_ok=True)
d.to_csv(f"{base}/kozak/panels/kozak_all_positions.tsv", sep="\t", index=False)
canon = d[d["position"].isin([-6, -5, -4, -3, -2, -1, 4, 5, 6])].copy()
ctrl = d[d["position"].isin([-10, -9, -8, -7, 7, 8, 9, 10])].copy()
canon.to_csv(f"{base}/kozak/kozak_mutations.tsv", sep="\t", index=False)
ctrl.to_csv(f"{base}/kozak/panels/kozak_negative_control.tsv", sep="\t", index=False)
print("kozak rows", len(d), "genes", d["gene"].nunique(),
      "canonical", len(canon), "control", len(ctrl))
PY

"$PY" scripts/codon_type_scan.py --summarize-only --out-dir "$BASE/codon"
"$PY" scripts/region_partition_equal_window.py --summarize-only --out-dir "$BASE/region"
"$PY" scripts/kozak_scan.py --summarize-only --out-dir "$BASE/kozak"

cd "$PAPER/figures"   # ../.. == phytoTrans
"$PY2" scripts/fig5_kozak_anova.py \
  --input "../../PhytoTE/$BASE/kozak/panels/kozak_all_positions.tsv" \
  --out-dir "../../PhytoTE/$BASE/kozak/panels"

mkdir -p "$SEQ/panels"
cp "../../PhytoTE/$BASE/codon/summary/codon64_ranking.tsv" "$SEQ/panels/codon64_ranking.tsv"
cp "../../PhytoTE/$BASE/codon/scan.tsv" "$SEQ/panels/codon_scan_all_ath.tsv"
cp "../../PhytoTE/$BASE/region/summary/partition_summary.tsv" "$SEQ/panels/partition_summary.tsv"
cp "../../PhytoTE/$BASE/region/summary/partition_by_gene.tsv" "$SEQ/panels/partition_by_gene.tsv"
cp "../../PhytoTE/$BASE/region/region_partition_raw.tsv" "$SEQ/panels/region_partition_raw.tsv"
cp "../../PhytoTE/$BASE/kozak/summary/position_summary.tsv" "$SEQ/panels/kozak_position_summary.tsv"
cp "../../PhytoTE/$BASE/kozak/kozak_mutations.tsv" "$SEQ/panels/kozak_mutations_canonical.tsv"
cp "../../PhytoTE/$BASE/kozak/panels/kozak_negative_control.tsv" "$SEQ/panels/kozak_negative_control.tsv"
cp "../../PhytoTE/$BASE/kozak/panels/kozak_anova_omnibus.tsv" "$SEQ/panels/kozak_anova_omnibus.tsv"
cp "../../PhytoTE/$BASE/kozak/panels/kozak_anova_posthoc.tsv" "$SEQ/panels/kozak_anova_posthoc.tsv"
cp "../../PhytoTE/$BASE/kozak/panels/kozak_anova_group_summary.tsv" "$SEQ/panels/kozak_anova_group_summary.tsv"
cp "../../PhytoTE/$BASE/kozak/panels/kozak_anova_report.md" "$SEQ/panels/kozak_anova_report.md"

"$PY2" scripts/fig4_sequence_attribution.py --only codon,kozak,region \
  --codon "../../PhytoTE/$BASE/codon/summary/codon64_ranking.tsv" \
  --kozak "../../PhytoTE/$BASE/kozak/summary/position_summary.tsv" \
  --region "../../PhytoTE/$BASE/region/summary/partition_summary.tsv" \
  --out-dir "$SEQ"

echo "[finalize] done $(date -Is)"
