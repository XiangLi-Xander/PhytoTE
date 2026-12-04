"""Convert gene-level RPF/RNA counts into a PhytoTE table using genome + GTF.

Companion to ``build_te_from_counts.py``. Instead of a cDNA FASTA, the
representative transcript of each gene is reconstructed from the genomic FASTA
and the GTF exon coordinates (spliced, strand-aware); the CDS boundaries then
come from the GTF CDS features mapped to transcript coordinates.

The counts -> TPM/TE logic is shared with ``build_te_from_counts.py``::

    RNA TPM   = (rna_count / tx_len)  / sum_g(rna_count_g / tx_len_g)  * 1e6
    RPF "TPM" = (rpf_count / cds_len) / sum_g(rpf_count_g / cds_len_g) * 1e6
    TE        = RPF TPM / RNA TPM

Reference files follow ``data/ref/refs_download_links.csv`` (Ensembl Plants
release 63). Example::

    python scripts/build_te_from_genome.py \
        --genome data/ref/genomes/arabidopsis_thaliana/Arabidopsis_thaliana.TAIR10.dna.toplevel.fa.gz \
        --gtf    data/ref/genomes/arabidopsis_thaliana/Arabidopsis_thaliana.TAIR10.63.gtf.gz \
        --organism "Arabidopsis thaliana" --out data/te_ath.tsv
"""
from __future__ import annotations

import argparse
import gzip
import os
import sys
from collections import defaultdict
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import build_te_from_counts as bt  # noqa: E402

PROJECT_ROOT = bt.PROJECT_ROOT
DEFAULT_COUNTS = bt.DEFAULT_COUNTS
COMPLEMENT = str.maketrans("ACGTN", "TGCAN")

# Biotype values that mean "the mRNA of a protein-coding gene".  Ensembl writes
# ``protein_coding`` while NCBI RefSeq writes ``mRNA``; both must pass the
# protein-coding check in ``pick_transcripts_genome``.
CODING_BIOTYPES = {"protein_coding", "mRNA", "mrna"}


def _normalize_biotype(biotype: str) -> str:
    return "protein_coding" if biotype in CODING_BIOTYPES else biotype


def revcomp(seq: str) -> str:
    return seq.translate(COMPLEMENT)[::-1]


# --------------------------------------------------------------------------- #
# genome + GTF
# --------------------------------------------------------------------------- #
def scan_gtf(path: str, genes: Set[str]) -> Tuple[Dict[str, Dict[str, object]], Set[str]]:
    """Collect exon/CDS records for transcripts whose gene is in ``genes``."""
    tx_info: Dict[str, Dict[str, object]] = {}
    seqnames: Set[str] = set()
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt") as handle:
        for line in handle:
            if line.startswith("#"):
                continue
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 9 or parts[2] not in ("exon", "CDS"):
                continue
            attr = dict(bt.GTF_ATTR.findall(parts[8]))
            gid = attr.get("gene_id")
            tid = attr.get("transcript_id")
            if not tid or gid not in genes:
                continue
            biotype = attr.get("transcript_biotype", attr.get("gene_biotype", ""))
            rec = tx_info.setdefault(
                tid,
                {"gene_id": gid, "chrom": parts[0], "strand": parts[6], "biotype": biotype, "exon": [], "cds": []},
            )
            # Some annotations (e.g. NCBI RefSeq) only carry the biotype on the
            # ``exon`` rows; keep it once we see any non-empty value.
            if biotype:
                rec["biotype"] = _normalize_biotype(biotype)
            rec["exon" if parts[2] == "exon" else "cds"].append((int(parts[3]), int(parts[4])))  # type: ignore[union-attr]
            seqnames.add(parts[0])
    return tx_info, seqnames


def read_genome(path: str, wanted: Set[str]) -> Dict[str, str]:
    """Load only the requested sequence regions (chromosomes) into memory."""
    genome: Dict[str, str] = {}
    name, chunks = None, []
    opener = gzip.open if path.endswith(".gz") else open
    keep = False
    with opener(path, "rt") as handle:
        for line in handle:
            if line.startswith(">"):
                if name is not None and keep:
                    genome[name] = "".join(chunks).upper()
                head = line[1:].strip()
                name = head.split()[0]
                keep = name in wanted
                chunks = []
            elif keep:
                chunks.append(line.strip())
    if name is not None and keep:
        genome[name] = "".join(chunks).upper()
    return genome


def transcript_sequence(genome: Dict[str, str], chrom: str, exons, strand: str) -> Optional[str]:
    """Splice exons in transcript order.

    ``exons`` must already be ordered 5'->3' along the transcript. For the minus
    strand each exon is reverse-complemented *individually* before concatenation
    (revcomp of a concatenation would reverse the exon order as well).
    """
    if chrom not in genome:
        return None
    chrom_seq = genome[chrom]
    parts = []
    for start, end in exons:
        seg = chrom_seq[start - 1 : end]
        if not seg:
            return None
        parts.append(seg if strand == "+" else revcomp(seg))
    return "".join(parts)


def pick_transcripts_genome(genome: Dict[str, str], tx_info: Dict[str, Dict[str, object]]):
    rows = []
    for tid, info in tx_info.items():
        if info.get("biotype") and info["biotype"] != "protein_coding":
            continue
        exons = sorted(info["exon"], reverse=(info["strand"] == "-"))  # type: ignore[arg-type]
        cds = sorted(info["cds"])  # type: ignore[arg-type]
        if not exons or not cds:
            continue
        seq = transcript_sequence(genome, str(info["chrom"]), exons, str(info["strand"]))
        if seq is None:
            continue
        regions = extract_from_genome(seq, exons, cds, str(info["strand"]))
        if regions is None:
            continue
        rows.append((info["gene_id"], tid, len(seq), *regions))
    return pd.DataFrame(rows, columns=["gene_id", "tx_id", "tx_len", "utr5_sequence", "cds_sequence", "utr3_sequence"])


def extract_from_genome(seq: str, exons, cds, strand: str):
    def tx_coord(pos: int) -> int:
        cumulative = 0
        for start, end in exons:
            if start <= pos <= end:
                return cumulative + (pos - start if strand == "+" else end - pos)
            cumulative += end - start + 1
        return -1

    if strand == "+":
        tx_start = tx_coord(cds[0][0])
        tx_end = tx_coord(cds[-1][1])
    else:
        tx_start = tx_coord(cds[-1][1])
        tx_end = tx_coord(cds[0][0])
    if tx_start < 0 or tx_end < tx_start:
        return None
    cds_seq = seq[tx_start : tx_end + 1]
    if len(cds_seq) % 3 != 0 or cds_seq[:3] != "ATG":
        return None
    return seq[:tx_start], cds_seq, seq[tx_end + 1 :]


def longest_per_gene(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    idx = df.groupby("gene_id")["tx_len"].idxmax()
    return df.loc[idx].reset_index(drop=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--counts", default=DEFAULT_COUNTS)
    parser.add_argument("--genome", required=True)
    parser.add_argument("--gtf", required=True)
    parser.add_argument("--organism", required=True)
    parser.add_argument("--aggregate", choices=("gene", "pair"), default="gene")
    parser.add_argument("--te-transform", choices=("log2", "none"), default="log2")
    parser.add_argument("--clip-quantile", type=float, default=0.999)
    parser.add_argument("--min-rpf", type=float, default=10.0)
    parser.add_argument("--min-rna", type=float, default=10.0)
    parser.add_argument("--val-frac", type=float, default=0.15)
    parser.add_argument("--test-frac", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    raw = bt.load_counts(args.counts, args.organism)
    genes = set(raw["gene_id"].unique())
    print(f"[build] {len(raw)} count rows, {len(genes)} unique genes for '{args.organism}'")

    tx_info, seqnames = scan_gtf(args.gtf, genes)
    print(f"[build] GTF: {len(tx_info)} transcripts on {len(seqnames)} sequences for these genes")
    if not tx_info:
        raise SystemExit("No GTF transcripts matched the counts gene IDs (check ID style / organism).")

    genome = read_genome(args.genome, seqnames)
    print(f"[build] loaded {len(genome)} sequences from genome")

    seq_df = pick_transcripts_genome(genome, tx_info)
    seq_df = longest_per_gene(seq_df)
    print(f"[build] {len(seq_df)} genes with a valid protein-coding transcript")

    lengths = pd.DataFrame(
        {
            "gene_id": seq_df["gene_id"],
            "tx_len": seq_df["cds_sequence"].str.len()
            + seq_df["utr5_sequence"].str.len()
            + seq_df["utr3_sequence"].str.len(),
            "cds_len": seq_df["cds_sequence"].str.len(),
        }
    )
    counts = bt.compute_tpm_and_te(raw, lengths, args.min_rpf, args.min_rna)
    te = bt.aggregate_counts(counts, args.aggregate)
    df = te.merge(seq_df.rename(columns={"tx_id": "transcript_id"}), on="gene_id", how="inner")
    print(f"[build] {len(df)} rows with sequence")
    if df.empty:
        raise SystemExit("No overlap between counts and transcripts after extraction.")

    if args.clip_quantile and 0 < args.clip_quantile < 1:
        lo, hi = df["TE"].quantile([1 - args.clip_quantile, args.clip_quantile])
        n_clip = int(((df["TE"] < lo) | (df["TE"] > hi)).sum())
        df["TE"] = df["TE"].clip(lo, hi)
        print(f"[build] winsorised TE to [{lo:.4g}, {hi:.4g}] ({n_clip} clipped)")
    if args.te_transform == "log2":
        df["TE"] = np.log2(df["TE"])

    df = bt.assign_splits(df, args.val_frac, args.test_frac, args.seed)
    df = df[["tx_id", "utr5_sequence", "cds_sequence", "utr3_sequence", "abundance", "TE", "split"]]
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    df.to_csv(args.out, sep="\t", index=False)
    print(f"[build] wrote {len(df)} rows to {args.out}")
    print(df["split"].value_counts().to_string())
    print("TE   :", df["TE"].describe()[["min", "25%", "50%", "75%", "max"]].to_dict())
    print("abund:", df["abundance"].describe()[["min", "25%", "50%", "75%", "max"]].to_dict())


if __name__ == "__main__":
    main()
