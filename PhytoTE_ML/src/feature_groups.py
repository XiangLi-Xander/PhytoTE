"""Map handcrafted feature names to interpretable feature sets (for ablation)."""
from __future__ import annotations

from typing import Dict, List

GROUP_ORDER: List[str] = [
    "Abundance (TPM)",
    "Length",
    "UTR5 composition",
    "CDS composition",
    "UTR3 composition",
    "Codon usage",
    "Amino-acid composition",
    "Regulatory motifs",
    "Other",
]

GROUP_COLORS: Dict[str, str] = {
    "Abundance (TPM)": "#d62728",
    "Length": "#7f7f7f",
    "UTR5 composition": "#1f77b4",
    "CDS composition": "#2ca02c",
    "UTR3 composition": "#17becf",
    "Codon usage": "#ff7f0e",
    "Amino-acid composition": "#9467bd",
    "Regulatory motifs": "#8c564b",
    "Other": "#bcbd22",
}


def group_of(name: str) -> str:
    # global
    if name in ("abundance", "log_abundance"):
        return "Abundance (TPM)"
    if name in (
        "log_utr5_len", "log_cds_len", "log_utr3_len", "log_tx_len",
        "cds_codon_count", "utr5_frac", "cds_frac", "utr3_frac",
    ):
        return "Length"
    # per-region composition / dinucleotide
    for reg, grp in (
        ("utr5", "UTR5 composition"),
        ("cds", "CDS composition"),
        ("utr3", "UTR3 composition"),
    ):
        if name.startswith(f"{reg}_"):
            if name in ("cds_kozak_p4_A", "cds_kozak_p4_C", "cds_kozak_p4_G", "cds_kozak_p4_T"):
                return "Regulatory motifs"
            if name in ("cds_gc1", "cds_gc2", "cds_gc3"):
                return "CDS composition"
            if name.startswith("cds_aa_") or name in ("cds_gravy", "cds_aromaticity"):
                return "Amino-acid composition"
            if name in ("cds_enc", "cds_ambiguous_codon_frac", "cds_stop_TAA", "cds_stop_TAG", "cds_stop_TGA"):
                return "Codon usage" if name == "cds_enc" else "Other"
            if name.startswith("utr5_uorf") or name in (
                "utr5_atg_density", "utr5_pyrimidine_tail",
            ) or name.startswith("utr5_kozak_m3_"):
                return "Regulatory motifs"
            if name.startswith("utr3_polya") or name.startswith("utr3_are"):
                return "Regulatory motifs"
            return grp
    # reference / codon features
    if name in ("cai", "frac_optimal_codons", "frac_rare_codons"):
        return "Codon usage"
    return "Other"


def names_for_groups(names: List[str]) -> Dict[str, List[int]]:
    out: Dict[str, List[int]] = {g: [] for g in GROUP_ORDER}
    for i, n in enumerate(names):
        out[group_of(n)].append(i)
    return out
