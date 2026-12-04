"""Rebuild the whole PhytoTE training table from the counts file, in one command.

For every species listed in ``SPECIES`` it runs ``build_te_from_genome.py``
(genome + GTF -> 5'UTR/CDS/3'UTR, true TPM, true TE), then concatenates the
per-species tables into one combined TSV with a ``species`` column.

Typical update workflow
-----------------------
1. Drop the new counts file at ``data/rpf_rna_pairs_counts.csv.gz`` (same columns:
   study, pair_id, organism, gene_id, rpf_count, rna_count).
2. (Only for new species/assemblies) download the genome + GTF, see
   ``data/ref/refs_download_links.csv``, and add an entry to ``SPECIES`` below.
3. Run::

       python scripts/build_combined_dataset.py

4. Train::

       python -m src.train --config config/combined_mrnabert.yml --output_dir runs/combined_mrnabert

Usage
-----
    python scripts/build_combined_dataset.py                 # all species
    python scripts/build_combined_dataset.py --tags ath zma  # subset
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Dict, List

import numpy as np
import pandas as pd

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BUILD = os.path.join(PROJECT_ROOT, "scripts", "build_te_from_genome.py")

# tag -> organism / genome / gtf.  Add a row when adding a species.
# Paths are relative to PROJECT_ROOT.  The directory name under data/ref/genomes
# is arbitrary; keep it matching the download links.
#
# ``organism`` is the canonical label shown in logs.  ``organism_aliases``
# (optional, comma-separated) lists other labels in the counts file that share
# the same reference/annotation and must be pooled with it — e.g. the counts
# file labels IRGSP-1.0 both "Oryza sativa" and "Oryza sativa Japonica Group".
#
# The species below cover every organism present in the counts file
# ``data/rpf_rna_pairs_counts.csv.gz`` (checked 2026-10-07).  Entries whose
# reference files are still missing (marked "download ...") are registered but
# skipped by ``build_combined_dataset.py`` until the file is downloaded with
# ``python scripts/download_refs.py``.
SPECIES: Dict[str, Dict[str, str]] = {
    "ath": {
        "organism": "Arabidopsis thaliana",
        "genome": "data/ref/genomes/arabidopsis_thaliana/Arabidopsis_thaliana.TAIR10.dna.toplevel.fa.gz",
        "gtf": "data/ref/genomes/arabidopsis_thaliana/Arabidopsis_thaliana.TAIR10.63.gtf.gz",
    },
    "zma": {
        "organism": "Zea mays",
        "genome": "data/ref/genomes/zea_mays/Zea_mays.Zm-B73-REFERENCE-NAM-5.0.dna.toplevel.fa.gz",
        "gtf": "data/ref/genomes/zea_mays/Zea_mays.Zm-B73-REFERENCE-NAM-5.0.63.chr.gtf.gz",
    },
    "sly": {
        "organism": "Solanum lycopersicum",
        "genome": "data/ref/genomes/solanum_lycopersicum_gca000188115v5cm/Solanum_lycopersicum_gca000188115v5cm.SL4.0.dna.toplevel.fa.gz",
        "gtf": "data/ref/genomes/solanum_lycopersicum_gca000188115v5cm/Solanum_lycopersicum_gca000188115v5cm.SL4.0.63.chr.gtf",
    },
    # IRGSP-1.0 is japonica; the counts file labels the same reference both as
    # "Oryza sativa" and "Oryza sativa Japonica Group", so pool the two under
    # the japonica label.
    "osa": {
        "organism": "Oryza sativa Japonica Group",
        "organism_aliases": "Oryza sativa",
        "genome": "data/ref/genomes/oryza_sativa/Oryza_sativa.IRGSP-1.0.dna.toplevel.fa.gz",
        "gtf": "data/ref/genomes/oryza_sativa/Oryza_sativa.IRGSP-1.0.63.chr.gtf.gz",
    },
    "osaind": {
        "organism": "Oryza sativa Indica Group",
        "genome": "data/ref/genomes/oryza_indica/Oryza_indica.ASM465v1.dna.toplevel.fa.gz",
        "gtf": "data/ref/genomes/oryza_indica/Oryza_indica.ASM465v1.63.chr.gtf.gz",
    },
    "gmx": {
        "organism": "Glycine max",
        "genome": "data/ref/genomes/glycine_max/Glycine_max.Glycine_max_v2.1.dna.toplevel.fa.gz",  # download: see refs_download_links.csv
        "gtf": "data/ref/genomes/glycine_max/Glycine_max.Glycine_max_v2.1.63.chr.gtf",
    },
    "bna": {
        "organism": "Brassica napus",
        "genome": "data/ref/genomes/brassica_napus/Brassica_napus.AST_PRJEB5043_v1.dna.toplevel.fa.gz",  # download: see refs_download_links.csv
        "gtf": "data/ref/genomes/brassica_napus/Brassica_napus.AST_PRJEB5043_v1.63.gtf.gz",  # download: see refs_download_links.csv
    },
    "sbi": {
        "organism": "Sorghum bicolor",
        "genome": "data/ref/genomes/sorghum_bicolor/GCF_000003195.3_Sorghum_bicolor_NCBIv3_genomic.fna.gz",
        "gtf": "data/ref/genomes/sorghum_bicolor/GCF_000003195.3_Sorghum_bicolor_NCBIv3_genomic.gtf",
    },
    "cre": {
        "organism": "Chlamydomonas reinhardtii",
        "genome": "data/ref/genomes/chlamydomonas_reinhardtii/Chlamydomonas_reinhardtii.Chlamydomonas_reinhardtii_v5.5.dna.toplevel.fa.gz",
        "gtf": "data/ref/genomes/chlamydomonas_reinhardtii/Chlamydomonas_reinhardtii.Chlamydomonas_reinhardtii_v5.5.63.chr.gtf.gz",
    },
    "tae": {
        "organism": "Triticum aestivum",
        "genome": "data/ref/genomes/triticum_aestivum/Triticum_aestivum.IWGSC.dna.toplevel.fa.gz",
        "gtf": "data/ref/genomes/triticum_aestivum/Triticum_aestivum.IWGSC.63.gtf",
    },
}


def organism_names(spec: Dict[str, str]) -> List[str]:
    """All count-file organism labels that map to this reference.

    ``organism`` is the canonical label (used in logs); ``organism_aliases``
    optionally lists other labels that share the same reference and are pooled
    with it (comma-separated).
    """
    names = [o.strip() for o in spec["organism"].split(",") if o.strip()]
    names += [o.strip() for o in spec.get("organism_aliases", "").split(",") if o.strip()]
    return names


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--counts", default=os.path.join(PROJECT_ROOT, "data", "rpf_rna_pairs_counts.csv.gz"))
    parser.add_argument("--tags", nargs="*", default=list(SPECIES), help="subset of species tags to build")
    parser.add_argument("--out", default=os.path.join(PROJECT_ROOT, "data", "te_combined.tsv"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--jobs", type=int, default=1,
                        help="build this many species in parallel (each is an independent process)")
    return parser.parse_args()


def counts_by_organism(counts: str) -> Dict[str, int]:
    """Number of count rows per organism string (for coverage checks)."""
    org = pd.read_csv(counts, usecols=["organism"], dtype=str, low_memory=False)["organism"]
    return {str(k): int(v) for k, v in org.value_counts().items()}


def build_one(tag: str, counts: str) -> str:
    spec = SPECIES[tag]
    out = os.path.join(PROJECT_ROOT, "data", f"te_{tag}.tsv")
    for key in ("genome", "gtf"):
        ref = os.path.join(PROJECT_ROOT, spec[key])
        if not os.path.exists(ref):
            raise SystemExit(
                f"[{tag}] missing {key}: {ref}\n"
                f"        run `python scripts/download_refs.py` first."
            )
    cmd = [
        sys.executable, BUILD,
        "--counts", counts,
        "--genome", os.path.join(PROJECT_ROOT, spec["genome"]),
        "--gtf", os.path.join(PROJECT_ROOT, spec["gtf"]),
        "--organism", ",".join(organism_names(spec)),
        "--out", out,
    ]
    print(f"\n===== [{tag}] {spec['organism']} =====", flush=True)
    subprocess.run(cmd, check=True)
    return out


def main() -> None:
    args = parse_args()
    n_by_org = counts_by_organism(args.counts)

    # Warn about organisms present in the counts file that no SPECIES entry maps,
    # so a new counts drop never gets silently ignored.
    covered = {o for spec in SPECIES.values() for o in organism_names(spec)}
    uncovered = {o: n for o, n in n_by_org.items() if o not in covered}
    if uncovered:
        print("[warn] organisms in counts but not mapped by SPECIES "
              "(add an entry above to include them):", flush=True)
        for org, n in sorted(uncovered.items(), key=lambda kv: -kv[1]):
            print(f"       {org}: {n} rows", flush=True)

    parts: List[pd.DataFrame] = []
    todo: List[str] = []
    for tag in args.tags:
        if tag not in SPECIES:
            raise SystemExit(f"Unknown tag '{tag}' (known: {list(SPECIES)})")
        spec = SPECIES[tag]
        orgs = organism_names(spec)
        if sum(n_by_org.get(o, 0) for o in orgs) == 0:
            print(f"[skip] {tag}: no rows for {orgs} in the counts file", flush=True)
            continue
        missing = [key for key in ("genome", "gtf")
                   if not os.path.exists(os.path.join(PROJECT_ROOT, spec[key]))]
        if missing:
            print(f"[skip] {tag}: missing reference file(s) {missing}; "
                  f"run `python scripts/download_refs.py --only {tag}` "
                  f"(see data/ref/refs_download_links.csv)", flush=True)
            continue
        todo.append(tag)

    def _job(tag: str) -> pd.DataFrame:
        path = build_one(tag, args.counts)
        df = pd.read_csv(path, sep="\t")
        df.insert(0, "species", tag)
        return df

    jobs = max(1, int(args.jobs))
    print(f"[build] {len(todo)} species (jobs={jobs}): {todo}", flush=True)
    if jobs == 1:
        for tag in todo:
            parts.append(_job(tag))
    else:
        with ThreadPoolExecutor(max_workers=jobs) as ex:
            futures = {ex.submit(_job, tag): tag for tag in todo}
            for fut in as_completed(futures):
                tag = futures[fut]
                try:
                    parts.append(fut.result())
                except Exception as exc:  # noqa: BLE001
                    raise SystemExit(f"[{tag}] build failed: {exc}")

    if not parts:
        raise SystemExit("No species could be built from the counts file.")

    combined = pd.concat(parts, ignore_index=True).sample(frac=1.0, random_state=args.seed).reset_index(drop=True)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    combined.to_csv(args.out, sep="\t", index=False)
    print(f"\n[combine] wrote {len(combined)} rows to {args.out}")
    print(combined.groupby(["species", "split"]).size().unstack(fill_value=0).to_string())


if __name__ == "__main__":
    main()
