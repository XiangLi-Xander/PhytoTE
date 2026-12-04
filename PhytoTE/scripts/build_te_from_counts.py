"""Convert gene-level RPF/RNA counts into a PhytoTE training table.

Input
-----
``data/rpf_rna_pairs_counts.csv.gz`` (GEO/paper collection) has one row per
(gene, sample pair)::

    study, pair_id, organism, rpf_sample_title, rna_sample_title,
    gene_id, rpf_count, rna_count, ...

We need per-transcript 5'UTR / CDS / 3'UTR sequences, which the counts file does
not provide, so we join against a cDNA FASTA + GTF annotation of the same
Ensembl Plants release (default: Arabidopsis TAIR10, release 36 == Araport11).

Target definition
-----------------
RNA abundance is a true **TPM** computed per pair through a transcript-length
normalisation; TE is the ratio of RPF density to mRNA density::

    RNA TPM      = (rna_count / tx_len)  / sum_g(rna_count_g / tx_len_g)  * 1e6
    RPF "TPM"    = (rpf_count / cds_len) / sum_g(rpf_count_g / cds_len_g) * 1e6
    TE           = RPF "TPM" / RNA TPM

``tx_len`` is the spliced transcript length (5'UTR + CDS + 3'UTR) of the
representative transcript and ``cds_len`` is its CDS length in nt. Normalising
RPF by CDS length and RNA by transcript length makes TE a ribosome-density /
mRNA-density ratio, i.e. the standard translation-efficiency definition.

Per-pair values are then pooled per gene (``--aggregate gene``, default) by
summing the length-normalised densities, i.e. ``TE = sum(rpf_tpm) / sum(rna_tpm)``
and ``abundance = mean(rna_tpm)``. ``--aggregate pair`` instead emits one row
per (pair, gene).

Note: gene IDs without a protein-coding transcript in the reference (roughly a
quarter of the IDs in the counts file, mostly ncRNA / older accessions) cannot be
length-normalised and are therefore excluded from the per-pair normalisation sum
as well as from the output. TPM is thus computed over the annotated
protein-coding subset.

Output
------
A TSV consumable by ``src/train.py``::

    tx_id  utr5_sequence  cds_sequence  utr3_sequence  abundance  TE  split

Usage
-----
    python scripts/build_te_from_counts.py                 # Arabidopsis, gene-level
    python scripts/build_te_from_counts.py --organism Zea\\ mays --aggregate pair
"""
from __future__ import annotations

import argparse
import gzip
import os
import re
from collections import defaultdict
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_COUNTS = os.path.join(PROJECT_ROOT, "data", "rpf_rna_pairs_counts.csv.gz")
DEFAULT_CDNA = os.path.join(
    PROJECT_ROOT, "..", "PhytoStall", "data", "reference",
    "Arabidopsis_thaliana.TAIR10.cdna.all.fa.gz",
)
DEFAULT_GTF = os.path.join(
    PROJECT_ROOT, "data", "reference", "Arabidopsis_thaliana.TAIR10.36.gtf.gz"
)
GTF_ATTR = re.compile(r'(\w+)\s+"([^"]*)"')


# --------------------------------------------------------------------------- #
# reference parsing
# --------------------------------------------------------------------------- #
def read_cdna(path: str) -> Tuple[Dict[str, str], Dict[str, List[str]], Dict[str, str]]:
    """Return (transcript -> sequence, gene -> [transcripts], transcript -> biotype)."""
    seqs: Dict[str, str] = {}
    gene_of: Dict[str, str] = {}
    biotype: Dict[str, str] = {}
    name, chunks = None, []
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt") as handle:
        for line in handle:
            if line.startswith(">"):
                if name is not None:
                    seqs[name] = "".join(chunks).upper().replace("U", "T")
                head = line[1:].strip()
                name = head.split()[0]
                gid, tb = "", ""
                for token in head.split():
                    if token.startswith("gene:"):
                        gid = token.split(":", 1)[1]
                    elif token.startswith("transcript_biotype:"):
                        tb = token.split(":", 1)[1]
                gene_of[name] = gid
                biotype[name] = tb
                chunks = []
            else:
                chunks.append(line.strip())
    if name is not None:
        seqs[name] = "".join(chunks).upper().replace("U", "T")
    gene_to_tx: Dict[str, List[str]] = defaultdict(list)
    for tx, gid in gene_of.items():
        gene_to_tx[gid].append(tx)
    return seqs, gene_to_tx, biotype


def read_gtf(path: str) -> Dict[str, Dict[str, object]]:
    """transcript -> {strand, exon:[(s,e)], cds:[(s,e)]} (1-based inclusive)."""
    tx_info: Dict[str, Dict[str, object]] = {}
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt") as handle:
        for line in handle:
            if line.startswith("#"):
                continue
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 9:
                continue
            feature = parts[2]
            if feature not in ("exon", "CDS"):
                continue
            attr = dict(GTF_ATTR.findall(parts[8]))
            tx = attr.get("transcript_id")
            if not tx:
                continue
            rec = tx_info.setdefault(tx, {"strand": parts[6], "exon": [], "cds": []})
            rec["strand"] = parts[6]
            coord = (int(parts[3]), int(parts[4]))
            rec["exon" if feature == "exon" else "cds"].append(coord)  # type: ignore[union-attr]
    return tx_info


def _tx_coord(pos: int, exons, strand: str) -> int:
    """Genomic -> transcript coordinate for a transcript-ordered exon list."""
    cumulative = 0
    for start, end in exons:
        if start <= pos <= end:
            return cumulative + (pos - start if strand == "+" else end - pos)
        cumulative += end - start + 1
    return -1


def extract_regions(seq: str, info: Dict[str, object]) -> Tuple[str, str, str] | None:
    """Split a cDNA into (5'UTR, CDS, 3'UTR); None when it cannot be trusted."""
    exons = sorted(info["exon"], key=lambda x: x[0], reverse=(info["strand"] == "-"))  # type: ignore[arg-type]
    cds = sorted(info["cds"], key=lambda x: x[0])  # type: ignore[arg-type]
    if not exons or not cds:
        return None
    if sum(e - s + 1 for s, e in exons) != len(seq):
        return None
    strand = str(info["strand"])
    # For '-' strand transcription runs from high to low genomic coordinates, so
    # the 5' end of the CDS is the largest coordinate and the 3' end the smallest.
    if strand == "+":
        tx_start = _tx_coord(cds[0][0], exons, strand)
        tx_end = _tx_coord(cds[-1][1], exons, strand)
    else:
        tx_start = _tx_coord(cds[-1][1], exons, strand)
        tx_end = _tx_coord(cds[0][0], exons, strand)
    if tx_start < 0 or tx_end < tx_start:
        return None
    cds_seq = seq[tx_start : tx_end + 1]
    utr3 = seq[tx_end + 1 :]
    if len(cds_seq) % 3 != 0 or cds_seq[:3] != "ATG":
        return None
    return seq[:tx_start], cds_seq, utr3


def pick_transcripts(seqs, gene_to_tx, biotype, tx_info) -> pd.DataFrame:
    """Longest valid protein-coding transcript per gene."""
    rows = []
    for gene, txs in gene_to_tx.items():
        candidates = []
        for tx in txs:
            if biotype.get(tx) != "protein_coding" or tx not in tx_info:
                continue
            regions = extract_regions(seqs[tx], tx_info[tx])
            if regions is None:
                continue
            candidates.append((len(seqs[tx]), tx, regions))
        if not candidates:
            continue
        _, tx, (u5, cds, u3) = max(candidates, key=lambda x: x[0])
        rows.append((gene, tx, u5, cds, u3))
    return pd.DataFrame(rows, columns=["gene_id", "tx_id", "utr5_sequence", "cds_sequence", "utr3_sequence"])


# --------------------------------------------------------------------------- #
# counts -> TE
# --------------------------------------------------------------------------- #
def load_counts(path: str, organism: str) -> pd.DataFrame:
    """Load counts for one organism (or several comma-separated aliases).

    Comma-separated aliases share a single reference, e.g. Ensembl
    ``Oryza sativa`` and NCBI ``Oryza sativa Japonica Group`` both map to
    IRGSP-1.0, so their pairs are pooled.
    """
    organisms = [o.strip() for o in organism.split(",") if o.strip()]
    df = pd.read_csv(
        path,
        usecols=["study", "pair_id", "organism", "gene_id", "rpf_count", "rna_count"],
        dtype={"study": str, "pair_id": str, "organism": str, "gene_id": str},
        low_memory=False,
    )
    df = df[df["organism"].isin(organisms)].copy()
    df["pair_id"] = df["study"].astype(str) + "|" + df["pair_id"].astype(str)
    return df


def compute_tpm_and_te(counts: pd.DataFrame, lengths: pd.DataFrame, min_rpf: float, min_rna: float) -> pd.DataFrame:
    """True TPM + density-ratio TE, per pair.

    ``lengths`` maps gene_id -> (tx_len, cds_len) for the representative
    transcript. Genes absent from it are dropped (they also cannot contribute to
    the normalisation sum because their length is unknown).
    """
    counts = counts.merge(lengths, on="gene_id", how="inner")
    # per-nucleotide density; bp vs kb only rescales the 1e6 constant.
    counts["rpf_rate"] = counts["rpf_count"] / counts["cds_len"]
    counts["rna_rate"] = counts["rna_count"] / counts["tx_len"]
    grouped = counts.groupby("pair_id")
    counts["rpf_tpm"] = counts["rpf_rate"] / grouped["rpf_rate"].transform("sum") * 1e6
    counts["rna_tpm"] = counts["rna_rate"] / grouped["rna_rate"].transform("sum") * 1e6
    counts["pair_te"] = counts["rpf_tpm"] / counts["rna_tpm"]
    counts["abundance"] = counts["rna_tpm"]
    counts = counts[(counts["rpf_count"] >= min_rpf) & (counts["rna_count"] >= min_rna)].copy()
    return counts


def aggregate_counts(counts: pd.DataFrame, mode: str) -> pd.DataFrame:
    if mode == "pair":
        out = counts.rename(columns={"pair_te": "TE"})[
            ["pair_id", "gene_id", "abundance", "TE"]
        ].copy()
        out["tx_id"] = out["gene_id"].astype(str) + "@" + out["pair_id"].astype(str)
        return out[["tx_id", "gene_id", "abundance", "TE"]]

    grouped = counts.groupby("gene_id", as_index=False).agg(
        rpf_tpm=("rpf_tpm", "sum"), rna_tpm=("rna_tpm", "sum"), n_pairs=("pair_id", "nunique")
    )
    grouped["TE"] = grouped["rpf_tpm"] / grouped["rna_tpm"]
    grouped["abundance"] = grouped["rna_tpm"] / grouped["n_pairs"]
    grouped["tx_id"] = grouped["gene_id"].astype(str)
    return grouped[["tx_id", "gene_id", "abundance", "TE"]]


def assign_splits(df: pd.DataFrame, val_frac: float, test_frac: float, seed: int) -> pd.DataFrame:
    rng = np.random.RandomState(seed)
    order = rng.permutation(len(df))
    n_test = int(round(len(df) * test_frac))
    n_val = int(round(len(df) * val_frac))
    split = np.array(["train"] * len(df), dtype=object)
    split[order[:n_val]] = "valid"
    split[order[n_val : n_val + n_test]] = "test"
    df = df.copy()
    df["split"] = split
    return df


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--counts", default=DEFAULT_COUNTS)
    parser.add_argument("--cdna", default=DEFAULT_CDNA)
    parser.add_argument("--gtf", default=DEFAULT_GTF)
    parser.add_argument("--organism", default="Arabidopsis thaliana")
    parser.add_argument("--aggregate", choices=("gene", "pair"), default="gene")
    parser.add_argument(
        "--te-transform",
        choices=("log2", "none"),
        default="log2",
        help="log2 compresses the multiplicative TE ratio (recommended); 'none' keeps raw TE.",
    )
    parser.add_argument(
        "--clip-quantile",
        type=float,
        default=0.999,
        help="winsorise TE at this upper/lower quantile to limit outlier influence.",
    )
    parser.add_argument("--min-rpf", type=float, default=10.0)
    parser.add_argument("--min-rna", type=float, default=10.0)
    parser.add_argument("--val-frac", type=float, default=0.15)
    parser.add_argument("--test-frac", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", default=os.path.join(PROJECT_ROOT, "data", "te_ath.tsv"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    print(f"[build] reading cDNA {args.cdna}")
    seqs, gene_to_tx, biotype = read_cdna(args.cdna)
    print(f"[build] {len(seqs)} transcripts, {len(gene_to_tx)} genes")
    print(f"[build] reading GTF {args.gtf}")
    tx_info = read_gtf(args.gtf)
    seq_df = pick_transcripts(seqs, gene_to_tx, biotype, tx_info)
    print(f"[build] {len(seq_df)} genes with a valid protein-coding transcript")
    lengths = pd.DataFrame(
        {
            "gene_id": seq_df["gene_id"],
            "tx_len": seq_df["utr5_sequence"].str.len()
            + seq_df["cds_sequence"].str.len()
            + seq_df["utr3_sequence"].str.len(),
            "cds_len": seq_df["cds_sequence"].str.len(),
        }
    )

    raw = load_counts(args.counts, args.organism)
    print(f"[build] {len(raw)} count rows for '{args.organism}'")
    counts = compute_tpm_and_te(raw, lengths, args.min_rpf, args.min_rna)
    print(f"[build] {len(counts)} count rows with length annotation after count filter")
    te = aggregate_counts(counts, args.aggregate)
    print(f"[build] {len(te)} rows after '{args.aggregate}' aggregation")

    df = te.merge(seq_df.rename(columns={"tx_id": "transcript_id"}), on="gene_id", how="inner")
    print(f"[build] {len(df)} rows with sequence")
    if df.empty:
        raise SystemExit("No overlap between counts and transcripts; check gene IDs / organism.")

    # TE is a multiplicative ratio: winsorise and (optionally) log2-compress so
    # MSE training is not dominated by a handful of low-RNA outliers.
    if args.clip_quantile and 0 < args.clip_quantile < 1:
        lo, hi = df["TE"].quantile([1 - args.clip_quantile, args.clip_quantile])
        n_clip = int(((df["TE"] < lo) | (df["TE"] > hi)).sum())
        df["TE"] = df["TE"].clip(lo, hi)
        print(f"[build] winsorised TE to [{lo:.4g}, {hi:.4g}] ({n_clip} values clipped)")
    if args.te_transform == "log2":
        df["TE"] = np.log2(df["TE"])
        print("[build] target = log2(TE)")

    df = assign_splits(df, args.val_frac, args.test_frac, args.seed)
    df = df[["tx_id", "utr5_sequence", "cds_sequence", "utr3_sequence", "abundance", "TE", "split"]]
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    df.to_csv(args.out, sep="\t", index=False)
    print(f"[build] wrote {len(df)} rows to {args.out}")
    print(df["split"].value_counts().to_string())
    print("TE   :", df["TE"].describe()[["min", "25%", "50%", "75%", "max"]].to_dict())
    print("abund:", df["abundance"].describe()[["min", "25%", "50%", "75%", "max"]].to_dict())


if __name__ == "__main__":
    main()
