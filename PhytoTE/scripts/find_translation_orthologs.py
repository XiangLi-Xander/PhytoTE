"""Identify, for every species, the ortholog of each Arabidopsis translation
panel gene -- by reciprocal best hits (RBH) with DIAMOND.

The panel (``data/translation_panel/translation_star_genes_ath.tsv``) lists ~30
conserved, non-ribosomal translation genes in *Arabidopsis thaliana*.  For each
target species we take its proteome, keep the best DIAMOND hit of every panel
protein, then keep it only if that hit's best hit back in Arabidopsis is the
panel protein itself (reciprocal best hit).  The species gene id is carried
through so it can be joined to the counts / training table.

Proteomes
---------
* Ensembl Plants species: the ``*.pep.all.fa.gz`` of the same release is derived
  from the genome URL in ``data/ref/refs_download_links.csv``.
* NCBI species: the ``*_cds_from_genomic.fna.gz`` is downloaded and translated
  (NCBI protein FASTA headers do not carry the GeneID required downstream).

Usage
-----
    python scripts/find_translation_orthologs.py --download          # all species
    python scripts/find_translation_orthologs.py --tags ath zma cre
"""
from __future__ import annotations

import argparse
import gzip
import os
import subprocess
import sys
from typing import Dict, List, Optional, Tuple

import pandas as pd

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "scripts"))
sys.path.insert(0, PROJECT_ROOT)

from build_combined_dataset import SPECIES  # noqa: E402

DEFAULT_PANEL = os.path.join(PROJECT_ROOT, "data", "translation_panel",
                             "translation_star_genes_ath.tsv")
DEFAULT_REFS = os.path.join(PROJECT_ROOT, "data", "ref", "refs_download_links.csv")
DEFAULT_PROTEOMES = os.path.join(PROJECT_ROOT, "data", "ref", "proteomes")
DEFAULT_OUT = os.path.join(PROJECT_ROOT, "data", "translation_panel", "orthologs.tsv")
DEFAULT_DIAMOND = os.path.join(PROJECT_ROOT, "tools", "diamond")

_B1 = "TTTTTTTTTTTTTTTTCCCCCCCCCCCCCCCCAAAAAAAAAAAAAAAAGGGGGGGGGGGGGGGG"
_B2 = "TTTTCCCCAAAAGGGGTTTTCCCCAAAAGGGGTTTTCCCCAAAAGGGGTTTTCCCCAAAAGGGG"
_B3 = "TCAGTCAGTCAGTCAGTCAGTCAGTCAGTCAGTCAGTCAGTCAGTCAGTCAGTCAGTCAGTCAG"
_AA = "FFLLSSSSYY**CC*WLLLLPPPPHHQQRRRRIIIMTTTTNNKKSSRRVVVVAAAADDEEGGGG"
_CODON = {f"{a}{b}{c}": aa for a, b, c, aa in zip(_B1, _B2, _B3, _AA)}


def translate(seq: str) -> str:
    seq = seq.upper().replace("U", "T")
    return "".join(_CODON.get(seq[i:i + 3], "X") for i in range(0, len(seq) - 2, 3))


# --------------------------------------------------------------------------- #
# proteome sources
# --------------------------------------------------------------------------- #
def _species_dir(tag: str) -> str:
    return os.path.basename(os.path.dirname(SPECIES[tag]["genome"]))


def _refs_table(refs_path: str) -> Dict[str, Dict[str, str]]:
    df = pd.read_csv(refs_path, dtype=str).fillna("")
    return {row["species"]: row for _, row in df.iterrows()}


ENSEMBL_BASE = "https://ftp.ebi.ac.uk/ensemblgenomes/pub/plants/release-63/fasta"
_DNA_SUFFIX = ".dna.toplevel.fa.gz"


def proteome_source(tag: str, refs: Dict[str, Dict[str, str]]) -> Tuple[str, str]:
    """Return (url, kind) with kind in {'ensembl_pep', 'ncbi_cds'}."""
    row = refs.get(_species_dir(tag), {})
    dirname = _species_dir(tag)
    cds = row.get("cds_url", "")
    if "NCBI" in row.get("source", "") and cds:
        return cds, "ncbi_cds"
    # Ensembl Plants: build the pep URL from the assembly stem (taken from the
    # Ensembl genome URL, or from the local genome filename when fasta_url is a
    # non-Ensembl link, e.g. the TAIR download for Arabidopsis).
    dna = row.get("fasta_url", "")
    if not dna.endswith(_DNA_SUFFIX):
        dna = row.get("local_genome", "")
    dna = os.path.basename(dna)
    if dna.endswith(_DNA_SUFFIX):
        stem = dna[: -len(_DNA_SUFFIX)]
        return f"{ENSEMBL_BASE}/{dirname}/pep/{stem}.pep.all.fa.gz", "ensembl_pep"
    if cds:
        return cds, "ncbi_cds"
    raise SystemExit(f"[{tag}] cannot derive a proteome URL; pass --proteome {tag}=<fasta>")


def download(url: str, dest: str) -> None:
    import urllib.request
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    print(f"[download] {url}\n        -> {dest}", flush=True)
    tmp = dest + ".part"
    urllib.request.urlretrieve(url, tmp)
    os.replace(tmp, dest)


def read_fasta(path: str):
    """Yield (header, sequence) from a (possibly gzipped) FASTA."""
    opener = gzip.open if path.endswith(".gz") else open
    name, chunks = None, []
    with opener(path, "rt") as handle:
        for line in handle:
            if line.startswith(">"):
                if name is not None:
                    yield name, "".join(chunks)
                name, chunks = line[1:].strip(), []
            else:
                chunks.append(line.strip())
    if name is not None:
        yield name, "".join(chunks)


def _attr(header: str, key: str) -> str:
    """Read an attribute from an Ensembl ('key:value') or NCBI ('[key=value]') header."""
    import re
    match = re.search(rf"(?:^|\s){re.escape(key)}:(\S+)", header)
    if match:
        return match.group(1)
    match = re.search(rf"\[{re.escape(key)}=([^\]]+)\]", header)
    return match.group(1) if match else ""


def load_species_proteins(path: str, kind: str, tag: str) -> Dict[str, Tuple[str, str]]:
    """Return {gene_id: (protein_id, sequence)} keeping the longest per gene."""
    proteins: Dict[str, Tuple[str, str]] = {}
    if kind == "ensembl_pep":
        for header, seq in read_fasta(path):
            pid = header.split()[0]
            gid = _attr(header, "gene")
            if not gid:
                continue
            gid = gid.upper()
            if gid not in proteins or len(seq) > len(proteins[gid][1]):
                proteins[gid] = (pid, seq)
    elif kind == "ncbi_cds":  # nucleotide CDS -> translate
        for header, seq in read_fasta(path):
            gid = _attr(header, "gene")
            pid = _attr(header, "protein_id") or header.split()[0]
            if not gid:
                continue
            prot = translate(seq)
            if gid not in proteins or len(prot) > len(proteins[gid][1]):
                proteins[gid] = (pid, prot.rstrip("*"))
    else:  # "plain": header id is used as both protein and gene id
        for header, seq in read_fasta(path):
            pid = header.split()[0]
            gid = pid.upper()
            if gid not in proteins or len(seq) > len(proteins[gid][1]):
                proteins[gid] = (pid, seq.rstrip("*"))
    print(f"[{tag}] {len(proteins)} proteins", flush=True)
    return proteins


def detect_kind(path: str) -> str:
    """Sniff a protein FASTA's header style to pick the id parser."""
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt") as handle:
        for line in handle:
            if line.startswith(">"):
                head = line.strip()
                if " gene:" in head or head[1:].startswith("gene:"):
                    return "ensembl_pep"
                if "[gene=" in head:
                    return "ncbi_cds"
                return "plain"
    return "plain"


def write_fasta(records, path: str) -> None:
    with open(path, "w") as handle:
        for name, seq in records:
            handle.write(f">{name}\n")
            for i in range(0, len(seq), 60):
                handle.write(seq[i:i + 60] + "\n")


# --------------------------------------------------------------------------- #
# DIAMOND RBH
# --------------------------------------------------------------------------- #
def run(cmd: List[str]) -> None:
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def diamond_best_hit(diamond: str, query: str, db: str, out: str,
                     evalue: float, tmp: str) -> Dict[str, Tuple[str, float, float]]:
    """Best hit per query: {qseqid: (sseqid, pident, evalue)}."""
    run([diamond, "blastp", "-q", query, "-d", db, "-o", out,
         "--outfmt", "6", "qseqid", "sseqid", "pident", "evalue", "bitscore",
         "--max-target-seqs", "1", "--evalue", str(evalue),
         "--very-sensitive", "--threads", "4", "--tmpdir", tmp])
    best: Dict[str, Tuple[str, float, float]] = {}
    if not os.path.exists(out):
        return best
    with open(out) as handle:
        for line in handle:
            q, s, pident, ev, bits = line.split("\t")
            pident, ev, bits = float(pident), float(ev), float(bits)
            if q not in best or bits > best[q][2]:
                best[q] = (s, pident, ev)
    return best


def find_for_species(diamond: str, tag: str, panel_prot: Dict[str, str],
                     ath_gene_of_prot: Dict[str, str], ath_prot_seqs: Dict[str, str],
                     proteins: Dict[str, Tuple[str, str]],
                     evalue: float, tmp_root: str) -> List[Dict[str, object]]:
    work = os.path.join(tmp_root, tag)
    os.makedirs(work, exist_ok=True)
    gene_to_prot = list(proteins.items())
    prot_to_gene = {pid: gid for gid, (pid, _) in proteins.items()}
    prot_seqs = {pid: seq for _gid, (pid, seq) in proteins.items()}

    species_faa = os.path.join(work, "species.faa")
    panel_faa = os.path.join(work, "panel.faa")
    ath_faa = os.path.join(work, "ath.faa")
    write_fasta(prot_seqs.items(), species_faa)
    write_fasta(panel_prot.items(), panel_faa)
    write_fasta(ath_prot_seqs.items(), ath_faa)

    sp_db = os.path.join(work, "species")
    ath_db = os.path.join(work, "ath")
    run([diamond, "makedb", "--in", species_faa, "-d", sp_db])
    run([diamond, "makedb", "--in", ath_faa, "-d", ath_db])

    # forward: panel protein -> species protein
    fwd = diamond_best_hit(diamond, panel_faa, sp_db, os.path.join(work, "fwd.tsv"),
                           evalue, work)
    # reverse: each best-hit species protein -> arabidopsis protein
    rev_faa = os.path.join(work, "rev_query.faa")
    best_species_prots = sorted({s for (s, _p, _e) in fwd.values()})
    write_fasta([(s, prot_seqs[s]) for s in best_species_prots if s in prot_seqs], rev_faa)
    rev = diamond_best_hit(diamond, rev_faa, ath_db, os.path.join(work, "rev.tsv"),
                           evalue, work)

    rows = []
    rbh = 0
    for ath_prot, (sp_prot, pident, ev) in fwd.items():
        back = rev.get(sp_prot)
        reciprocal = back is not None and back[0] == ath_prot
        rbh += int(reciprocal)
        rows.append({
            "species": tag,
            "ath_protein": ath_prot,
            "ath_gene_id": ath_gene_of_prot.get(ath_prot, ""),
            "gene_id": prot_to_gene.get(sp_prot, ""),
            "protein_id": sp_prot,
            "pident": round(pident, 2),
            "evalue": ev,
            "reciprocal_best_hit": reciprocal,
            "reverse_best": ath_gene_of_prot.get(back[0], "") if back else "",
        })
    print(f"[{tag}] forward hits={len(fwd)} RBH={rbh}", flush=True)
    return rows


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--panel", default=DEFAULT_PANEL)
    p.add_argument("--refs", default=DEFAULT_REFS)
    p.add_argument("--proteomes-dir", default=DEFAULT_PROTEOMES)
    p.add_argument("--tags", nargs="*", default=list(SPECIES))
    p.add_argument("--diamond", default=DEFAULT_DIAMOND)
    p.add_argument("--proteome", action="append", default=[],
                   help="tag=path override for a species protein FASTA "
                        "(any species, incl. ones not in refs_download_links.csv)")
    p.add_argument("--proteome-kind", action="append", default=[],
                   help="tag=ensembl_pep|ncbi_cds|plain to force a parser "
                        "(default: auto-detect from the FASTA header)")
    p.add_argument("--download", action="store_true", help="download missing proteomes")
    p.add_argument("--evalue", type=float, default=1e-5)
    p.add_argument("--strict", action="store_true",
                   help="keep only reciprocal best hits in the output")
    p.add_argument("--out", default=DEFAULT_OUT)
    p.add_argument("--tmp", default=os.path.join(PROJECT_ROOT, "runs", "ortholog_work"))
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if not os.path.exists(args.diamond):
        raise SystemExit(f"DIAMOND not found at {args.diamond}; "
                         f"set --diamond or run tools/download_diamond.sh")
    refs = _refs_table(args.refs)
    panel = pd.read_csv(args.panel, sep="\t")
    panel_ids = [str(g).upper() for g in panel["ath_gene_id"]]

    overrides = dict(ov.split("=", 1) for ov in args.proteome)
    forced_kind = dict(ov.split("=", 1) for ov in args.proteome_kind)
    species_fastas: Dict[str, Tuple[str, str]] = {}

    def species_kind(tag: str, source_kind: str) -> str:
        return forced_kind.get(tag) or source_kind

    def resolve_species(tag: str, download_ok: bool) -> Optional[Tuple[str, str]]:
        """Return (path, kind) for a species, downloading if needed.

        A ``--proteome <tag>=<fasta>`` override makes any (new) species usable
        without registering it in ``refs_download_links.csv`` / SPECIES.
        """
        if tag in overrides:
            path = overrides[tag]
            if not os.path.exists(path):
                raise SystemExit(f"[{tag}] --proteome file not found: {path}")
            return path, species_kind(tag, forced_kind.get(tag) or detect_kind(path))
        if tag not in SPECIES:
            raise SystemExit(
                f"[{tag}] unknown species: register it in refs_download_links.csv "
                f"(and build_combined_dataset.SPECIES), or pass --proteome {tag}=<fasta>"
            )
        path = os.path.join(args.proteomes_dir, f"{tag}.pep.fa.gz")
        url, kind = proteome_source(tag, refs)
        if not os.path.exists(path):
            if not download_ok:
                print(f"[skip] {tag}: missing {path} (use --download)", flush=True)
                return None
            download(url, path)
        return path, species_kind(tag, kind)

    # Arabidopsis panel proteins (needed as both query and reverse DB).
    ath = resolve_species("ath", args.download)
    if ath is None:
        raise SystemExit("Arabidopsis proteome unavailable; use --download")
    ath_path, ath_kind = ath
    ath_proteins = load_species_proteins(ath_path, ath_kind, "ath")
    ath_gene_of_prot = {pid: gid for gid, (pid, _s) in ath_proteins.items()}
    ath_prot_seqs = {pid: seq for _gid, (pid, seq) in ath_proteins.items()}
    panel_prot = {}
    for gid in panel_ids:
        if gid in ath_proteins:
            panel_prot[ath_proteins[gid][0]] = ath_proteins[gid][1]
    missing = [g for g in panel_ids if g not in ath_proteins]
    if missing:
        print(f"[panel] {len(missing)} panel genes have no Arabidopsis protein: {missing}",
              flush=True)
    print(f"[panel] {len(panel_prot)}/{len(panel_ids)} panel proteins found", flush=True)

    for tag in args.tags:
        resolved = resolve_species(tag, args.download)
        if resolved is None:
            continue
        species_fastas[tag] = resolved

    all_rows: List[Dict[str, object]] = []
    for tag, (path, kind) in species_fastas.items():
        proteins = load_species_proteins(path, kind, tag)
        rows = find_for_species(args.diamond, tag, panel_prot, ath_gene_of_prot,
                                ath_prot_seqs, proteins, args.evalue, args.tmp)
        all_rows.extend(rows)

    out = pd.DataFrame(all_rows)
    if out.empty:
        raise SystemExit("No orthologs found.")
    if args.strict:
        out = out[out["reciprocal_best_hit"]]
    out = out.sort_values(["ath_gene_id", "species", "reciprocal_best_hit"],
                          ascending=[True, True, False])
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    out.to_csv(args.out, sep="\t", index=False)
    print(f"\n[orthologs] wrote {len(out)} rows to {args.out}")
    print(out.groupby("species")["gene_id"].nunique().to_string())


if __name__ == "__main__":
    main()
