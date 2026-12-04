#!/usr/bin/env python
"""In-silico sequence attribution for PhytoTE (exploratory Fig. 4).

Four levels
-----------
region      : shuffle 5'UTR / CDS / 3'UTR sub-windows (composition preserving)
codon       : synonymous codon replacement / codon-order shuffling
saturation  : per-nucleotide saturation mutagenesis in the modelled windows
summarize   : aggregate shards, gene-level table, exploratory figures

The model is run at a fixed abundance and a fixed marker condition, so only the
sequence changes.  ``--freeze-context`` additionally pins the 8 context features
to the reference values, isolating the sequence tower from length/GC changes.

Usage
-----
    # smoke test (a few sequences)
    python scripts/seq_attribution.py --task region --smoke
    python scripts/seq_attribution.py --task codon --smoke
    python scripts/seq_attribution.py --task saturation --smoke
    python scripts/seq_attribution.py --task summarize

    # full exploratory run, sharded over 4 processes per task
    for k in 0 1 2 3; do
      python scripts/seq_attribution.py --task region --shard $k --nshards 4 &
      python scripts/seq_attribution.py --task codon --shard $k --nshards 4 &
      python scripts/seq_attribution.py --task saturation --shard $k --nshards 4 &
    done
    wait
    python scripts/seq_attribution.py --task summarize
"""
from __future__ import annotations

import argparse
import glob
import os
import random
import sys
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from src import ml_features as mf  # noqa: E402
from src.data import TEDataset, make_collate  # noqa: E402
from src.io_utils import (  # noqa: E402
    context_ref_from_meta,
    context_stats_from_meta,
    get_tokenizer_vocab,
    load_artifacts,
    move_batch,
)
from src.markers import MarkerFeatures  # noqa: E402
from src.model import PhytoTE  # noqa: E402

BASES = "ACGT"
STOP_CODONS = {"TAA", "TAG", "TGA"}

# 64 codons in the same A/C/G/T order used by src.ml_features.
CODONS = [a + b + c for a in BASES for b in BASES for c in BASES]
CODON_INDEX = {c: i for i, c in enumerate(CODONS)}
CODON_AA = {c: mf.AA_BY_CODON_INDEX[CODON_INDEX[c]] for c in CODONS}
SYNONYMS: Dict[str, List[str]] = {}
for _fam in mf.FAMILIES:
    _cods = [CODONS[i] for i in _fam]
    for _c in _cods:
        SYNONYMS[_c] = _cods

REGION_ORDER = [
    "utr5_all",
    "utr5_distal",
    "utr5_proximal",
    "kozak",
    "cds_start",
    "cds_end",
    "cds_all",
    "utr3_start",
    "utr3_end",
    "utr3_all",
    "all",
]


# --------------------------------------------------------------------------- #
# sequence helpers
# --------------------------------------------------------------------------- #
def clean(seq: object) -> str:
    if seq is None or (isinstance(seq, float) and np.isnan(seq)):
        return ""
    return str(seq).strip().upper().replace("U", "T").replace(" ", "")


def split_codons(cds: str) -> List[str]:
    return [cds[i : i + 3] for i in range(0, len(cds) - 2, 3)]


def gc(seq: str) -> float:
    return sum(1 for c in seq if c in "GC") / len(seq) if seq else 0.0


def block_budget(budget) -> bool:
    """True when the budget is the front/middle/back block scheme."""
    return str(budget.get("mode", "ends")) == "blocks"


def _block_ranges(length: int, width: int) -> List[Tuple[int, int]]:
    if width <= 0:
        return [(0, length)] if length else []
    if length <= 3 * width:
        return [(0, length)] if length else []
    mid = length // 2 - width // 2
    return [(0, width), (mid, mid + width), (length - width, length)]


def utr_block(budget, which: str) -> int:
    """Per-block width for ``utr5``/``utr3`` (0 for the legacy ends budget)."""
    if not block_budget(budget):
        return 0
    return int(budget[f"{which}_block"])


def modeled_codon_indices(n_codons: int, budget) -> List[int]:
    if block_budget(budget):
        width = int(budget.cds_block)
        if n_codons <= 3 * width:
            return list(range(n_codons))
        mid = n_codons // 2 - width // 2
        return (list(range(width))
                + list(range(mid, mid + width))
                + list(range(n_codons - width, n_codons)))
    start, end = int(budget.cds_start), int(budget.cds_end)
    if n_codons <= start + end:
        return list(range(n_codons))
    return list(range(start)) + list(range(n_codons - end, n_codons))


def modeled_utr_ranges(length: int, start: int, end: int,
                       block: int = 0) -> List[Tuple[int, int]]:
    """Genomic ranges the model actually reads (ends or block budget)."""
    if block and block > 0:
        return _block_ranges(length, block)
    if length <= start + end:
        return [(0, length)] if length else []
    return [(0, start), (length - end, length)]


def shuffle_nt(seq: str, ranges: Sequence[Tuple[int, int]], rng: random.Random) -> str:
    chars = list(seq)
    for a, b in ranges:
        if b > a:
            sub = chars[a:b]
            rng.shuffle(sub)
            chars[a:b] = sub
    return "".join(chars)


def shuffle_codons(codons: List[str], ranges: Sequence[Tuple[int, int]],
                   rng: random.Random) -> List[str]:
    out = list(codons)
    for a, b in ranges:
        sub = out[a:b]
        rng.shuffle(sub)
        out[a:b] = sub
    return out


def apply_region(name: str, u5: str, cds: str, u3: str, budget,
                 rng: random.Random) -> Tuple[str, str, str]:
    u5, u3 = clean(u5), clean(u3)
    codons = split_codons(clean(cds))
    n_cod = len(codons)
    m5 = min(len(u5), int(budget.utr5))
    u5_ranges = modeled_utr_ranges(
        len(u5), int(budget.utr5), 0, block=utr_block(budget, "utr5"))
    if block_budget(budget):
        cds_ranges = _block_ranges(n_cod, int(budget.cds_block))
    else:
        cds_ranges = [(0, min(int(budget.cds_start), n_cod))]
        if n_cod > int(budget.cds_start) + int(budget.cds_end):
            cds_ranges.append((n_cod - int(budget.cds_end), n_cod))
    u3_ranges = modeled_utr_ranges(
        len(u3), int(budget.utr3_start), int(budget.utr3_end),
        block=utr_block(budget, "utr3"))

    if name in ("utr5_all", "all"):
        u5 = shuffle_nt(u5, u5_ranges, rng)
    elif name == "utr5_distal":
        u5 = shuffle_nt(u5, [(0, min(50, m5))], rng)
    elif name == "utr5_proximal":
        end5 = len(u5) if block_budget(budget) else m5
        u5 = shuffle_nt(u5, [(max(0, end5 - 50), end5)], rng)
    elif name == "kozak":
        end5 = len(u5) if block_budget(budget) else m5
        u5 = shuffle_nt(u5, [(max(0, end5 - 6), end5)], rng)

    w_cds = int(budget.cds_block) if block_budget(budget) else None
    if name == "cds_start":
        w = w_cds or int(budget.cds_start)
        codons = shuffle_codons(codons, [(0, min(w, n_cod))], rng)
    elif name == "cds_end":
        w = w_cds or int(budget.cds_end)
        codons = shuffle_codons(codons, [(max(0, n_cod - w), n_cod)], rng)
    elif name in ("cds_all", "all"):
        codons = shuffle_codons(codons, cds_ranges, rng)

    w3 = int(budget.utr3_block) if block_budget(budget) else None
    if name == "utr3_start":
        w = w3 or int(budget.utr3_start)
        u3 = shuffle_nt(u3, [(0, min(w, len(u3)))], rng)
    elif name == "utr3_end":
        w = w3 or int(budget.utr3_end)
        u3 = shuffle_nt(u3, [(max(0, len(u3) - w), len(u3))], rng)
    elif name in ("utr3_all", "all"):
        u3 = shuffle_nt(u3, u3_ranges, rng)

    return u5, "".join(codons), u3


# --------------------------------------------------------------------------- #
# codon usage
# --------------------------------------------------------------------------- #
class CodonUsage:
    def __init__(self, cds_series: Sequence[str]):
        counts = np.zeros(64, dtype=np.float64)
        for cds in cds_series:
            counts += mf._codon_counts(clean(cds))[0]
        self.counts = counts
        self.w = mf.cai_reference_from_counts(counts[None, :])
        self.is_opt = mf.optimal_codons_from_counts(counts[None, :])
        self._rank: Dict[str, float] = {}
        for c in CODONS:
            v = float(self.w[CODON_INDEX[c]])
            self._rank[c] = v if v > 0 else 1e-6

    def rank(self, codon: str) -> float:
        return self._rank.get(codon, 1e-6)

    def optimal(self, codon: str) -> str:
        if codon in STOP_CODONS:
            return codon
        return max(SYNONYMS[codon], key=self.rank)

    def rare(self, codon: str) -> str:
        if codon in STOP_CODONS:
            return codon
        return min(SYNONYMS[codon], key=self.rank)

    def max_change(self, codon: str) -> str:
        if codon in STOP_CODONS:
            return codon
        fam = sorted(SYNONYMS[codon], key=self.rank)
        if fam[0] == fam[-1]:
            return codon
        # move away from the current end of the family
        if self.rank(codon) >= self.rank(fam[len(fam) // 2]):
            return fam[0]
        return fam[-1]

    def usage_class(self, codon: str) -> str:
        if codon in STOP_CODONS:
            return "stop"
        if self.is_opt[CODON_INDEX[codon]]:
            return "optimal"
        w = self.w[CODON_INDEX[codon]]
        if w <= 0:
            return "unobserved"
        if w < 0.2:
            return "rare"
        return "intermediate"


def codon_context(codon: str) -> Tuple[str, str]:
    return CODON_AA.get(codon, "?"), codon


def mutation_effect(ref_codon: str, alt_codon: str) -> Tuple[str, str, str]:
    aa_ref, aa_alt = CODON_AA.get(ref_codon, "?"), CODON_AA.get(alt_codon, "?")
    if aa_ref == aa_alt:
        effect = "synonymous"
    elif aa_alt == "*":
        effect = "stop_gained"
    elif aa_ref == "*":
        effect = "stop_lost"
    else:
        effect = "nonsynonymous"
    return aa_ref, aa_alt, effect


# --------------------------------------------------------------------------- #
# model scorer
# --------------------------------------------------------------------------- #
class Scorer:
    def __init__(self, run_dir: str, device: str = "cpu", batch_size: int = 32,
                 threads: int = 8):
        torch.set_num_threads(int(threads))
        self.device = torch.device(device if device != "cuda" or torch.cuda.is_available() else "cpu")
        self.cfg, self.meta, state = load_artifacts(run_dir)
        self.model = PhytoTE(self.cfg).to(self.device)
        self.model.load_state_dict(state)
        self.model.eval()
        self.vocab = get_tokenizer_vocab(self.cfg)
        self.mean, self.std = context_stats_from_meta(self.meta)
        self.context_ref = context_ref_from_meta(self.meta)
        marker_path = str((self.cfg.data.get("translation_markers") or {}).get("path", ""))
        if marker_path and not os.path.isabs(marker_path):
            marker_path = os.path.join(ROOT, marker_path)
        table = pd.read_csv(marker_path, sep="\t")
        self.markers = MarkerFeatures.from_meta(self.meta, table)
        self.batch_size = int(batch_size)

    def dataset(self, df: pd.DataFrame) -> TEDataset:
        marker = self.markers.transform(df["pair_id"].astype(str))
        return TEDataset(
            df,
            self.cfg,
            vocab=self.vocab,
            context_mean=self.mean,
            context_std=self.std,
            context_ref=self.context_ref,
            marker_matrix=marker,
        )

    def predict(self, df: pd.DataFrame, freeze_context: bool = False,
                ref_context: np.ndarray | None = None) -> np.ndarray:
        ds = self.dataset(df)
        if freeze_context and ref_context is not None:
            ds.context = np.asarray(ref_context, dtype=np.float32)
        loader = DataLoader(
            ds,
            batch_size=self.batch_size,
            shuffle=False,
            collate_fn=make_collate(),
            num_workers=0,
        )
        out = []
        with torch.no_grad():
            for batch in loader:
                batch = move_batch(batch, self.device)
                out.append(self.model(batch).float().cpu().numpy())
        return np.concatenate(out) if out else np.zeros(0, dtype=np.float32)


# --------------------------------------------------------------------------- #
# gene table / sharding
# --------------------------------------------------------------------------- #
def load_genes(data_path: str, pair_id: str, n: int, seed: int,
               gene_list: str | None = None) -> pd.DataFrame:
    if gene_list:
        df = pd.read_csv(gene_list, sep="\t")
        for c in ("utr5_sequence", "cds_sequence", "utr3_sequence"):
            df[c] = df[c].map(clean)
        if "gene" not in df.columns:
            df["gene"] = df["tx_id"].astype(str)
        if "pair_id" not in df.columns:
            df["pair_id"] = pair_id
        print(f"[genes] using shared list {gene_list} ({len(df)} genes)")
        return df.reset_index(drop=True)
    cols = ["species", "tx_id", "pair_id", "utr5_sequence", "cds_sequence",
            "utr3_sequence", "abundance", "TE", "split"]
    df = pd.read_csv(data_path, sep="\t", usecols=cols)
    df = df[(df["species"] == "ath") & (df["split"] == "test") & (df["pair_id"] == pair_id)]
    df = df.drop_duplicates("tx_id").reset_index(drop=True)
    for c in ("utr5_sequence", "cds_sequence", "utr3_sequence"):
        df[c] = df[c].map(clean)
    df = df[df["cds_sequence"].str.len() % 3 == 0].reset_index(drop=True)
    if n and n < len(df):
        order = np.argsort(df["TE"].to_numpy())
        take = np.linspace(0, len(order) - 1, n).astype(int)
        df = df.iloc[order[take]].reset_index(drop=True)
    # deterministic shuffle so shards are not TE-ordered
    df = df.sample(frac=1.0, random_state=int(seed)).reset_index(drop=True)
    df["gene"] = df["tx_id"].astype(str)
    return df


def shard_frame(df: pd.DataFrame, shard: int, nshards: int) -> pd.DataFrame:
    nshards = max(1, int(nshards))
    if nshards == 1:
        return df.reset_index(drop=True)
    return df.iloc[int(shard)::nshards].reset_index(drop=True)


def out_path(out_dir: str, task: str, name: str, shard: int) -> str:
    d = os.path.join(out_dir, task)
    os.makedirs(d, exist_ok=True)
    if int(shard) == 0:
        # keep a stable single-shard name; multi-shard runs write shardNN
        pass
    return os.path.join(d, f"shard{int(shard):02d}_{name}.tsv")


# --------------------------------------------------------------------------- #
# task: region
# --------------------------------------------------------------------------- #
def task_region(args, scorer: Scorer, all_genes: pd.DataFrame) -> None:
    genes = shard_frame(all_genes.iloc[: args.n_region].reset_index(drop=True),
                        args.shard, args.nshards)
    budget = scorer.cfg.data.mrnabert_budget
    ref_df = pd.DataFrame({
        "tx_id": ["ref::" + g for g in genes["gene"]],
        "utr5_sequence": genes["utr5_sequence"],
        "cds_sequence": genes["cds_sequence"],
        "utr3_sequence": genes["utr3_sequence"],
        "abundance": genes["abundance"].astype(float),
        "pair_id": args.pair_id,
    })
    ref_te = scorer.predict(ref_df)
    ref_ctx = scorer.dataset(ref_df).context

    rows = []
    for i, row in genes.iterrows():
        for region in REGION_ORDER:
            for rep in range(args.reps):
                rng = random.Random(args.seed + 1000 * i + 17 * rep)
                u5, cds, u3 = apply_region(region, row.utr5_sequence, row.cds_sequence,
                                           row.utr3_sequence, budget, rng)
                rows.append({
                    "tx_id": f"{row.gene}::{region}::{rep}",
                    "gene": row.gene,
                    "region": region,
                    "rep": rep,
                    "ref_idx": i,
                    "utr5_sequence": u5,
                    "cds_sequence": cds,
                    "utr3_sequence": u3,
                    "abundance": float(row.abundance),
                    "pair_id": args.pair_id,
                })
    df = pd.DataFrame(rows)
    pred = scorer.predict(df, freeze_context=args.freeze_context,
                          ref_context=ref_ctx[df["ref_idx"].to_numpy()])
    df["predicted_TE"] = pred
    df["te_ref"] = ref_te[df["ref_idx"].to_numpy()]
    df["delta_te"] = df["predicted_TE"] - df["te_ref"]
    df["abs_delta_te"] = df["delta_te"].abs()
    cols = ["gene", "region", "rep", "te_ref", "predicted_TE", "delta_te", "abs_delta_te"]
    df[cols].to_csv(out_path(args.out_dir, "region", "region", args.shard),
                    sep="\t", index=False)

    usage = CodonUsage(all_genes["cds_sequence"])
    ref_rows = []
    for i, row in genes.iterrows():
        cds = row.cds_sequence
        cds_codons = split_codons(cds)
        counts = mf._codon_counts(cds)[0]
        ref_feats, _ = mf.reference_features(
            counts[None, :], usage.w, usage.is_opt
        )
        cai, frac_opt, frac_rare = ref_feats[0]
        ref_rows.append({
            "gene": row.gene,
            "tx_id": row.gene,
            "te_ref": float(ref_te[i]),
            "measured_TE": float(row.TE),
            "abundance": float(row.abundance),
            "len_utr5": len(row.utr5_sequence),
            "len_cds": len(cds),
            "len_utr3": len(row.utr3_sequence),
            "gc_utr5": gc(row.utr5_sequence),
            "gc_cds": gc(cds),
            "gc_utr3": gc(row.utr3_sequence),
            "cai": float(cai),
            "frac_opt": float(frac_opt),
            "frac_rare": float(frac_rare),
            "enc": mf.effective_number_of_codons(counts),
            "n_codons": len(cds_codons),
        })
    pd.DataFrame(ref_rows).to_csv(out_path(args.out_dir, "region", "ref_te", args.shard),
                                  sep="\t", index=False)
    print(f"[region] {len(genes)} genes, {len(df)} mutants -> {args.out_dir}/region")


# --------------------------------------------------------------------------- #
# task: codon
# --------------------------------------------------------------------------- #
def _replace_codons(codons: List[str], indices: Sequence[int],
                     usage: CodonUsage, mode: str,
                     rng: random.Random | None = None) -> List[str]:
    out = list(codons)
    for i in indices:
        ref = out[i]
        if ref in STOP_CODONS:
            continue
        if mode == "optimal":
            alt = usage.optimal(ref)
        elif mode == "rare":
            alt = usage.rare(ref)
        elif mode == "maxchange":
            alt = usage.max_change(ref)
        elif mode == "random_syn":
            syn = [c for c in SYNONYMS[ref] if c != ref]
            alt = rng.choice(syn) if syn else ref
        else:
            raise ValueError(mode)
        out[i] = alt
    return out


def task_codon(args, scorer: Scorer, all_genes: pd.DataFrame) -> None:
    genes = shard_frame(all_genes.iloc[: args.n_codon].reset_index(drop=True),
                        args.shard, args.nshards)
    budget = scorer.cfg.data.mrnabert_budget
    usage = CodonUsage(all_genes["cds_sequence"])

    ref_df = pd.DataFrame({
        "tx_id": ["ref::" + g for g in genes["gene"]],
        "utr5_sequence": genes["utr5_sequence"],
        "cds_sequence": genes["cds_sequence"],
        "utr3_sequence": genes["utr3_sequence"],
        "abundance": genes["abundance"].astype(float),
        "pair_id": args.pair_id,
    })
    ref_te = scorer.predict(ref_df)
    ref_ctx = scorer.dataset(ref_df).context

    def add_row(rows, i, row, variant, codons, meta):
        rows.append({
            "tx_id": f"{row.gene}::{variant}",
            "gene": row.gene,
            "variant": variant,
            "ref_idx": i,
            "utr5_sequence": row.utr5_sequence,
            "cds_sequence": "".join(codons),
            "utr3_sequence": row.utr3_sequence,
            "abundance": float(row.abundance),
            "pair_id": args.pair_id,
            **meta,
        })

    global_rows: List[dict] = []
    position_rows: List[dict] = []
    family_rows: List[dict] = []

    for i, row in genes.iterrows():
        codons = split_codons(row.cds_sequence)
        n = len(codons)
        modeled = modeled_codon_indices(n, budget)
        windows = {}
        for j in modeled:
            windows[j] = "start" if n <= int(budget.cds_start) + int(budget.cds_end) else (
                "start" if j < int(budget.cds_start) else "end")

        # global variants
        specs = [
            ("global_optimal", "optimal"),
            ("global_rare", "rare"),
            ("global_maxchange", "maxchange"),
        ]
        for name, mode in specs:
            new = _replace_codons(codons, modeled, usage, mode)
            add_row(global_rows, i, row, name, new,
                    {"codon_index": -1, "window": "all", "ref_codon": "", "alt_codon": "",
                     "aa_ref": "", "aa_alt": "", "effect": mode})
        # codon-order shuffle
        rng = random.Random(args.seed + 7000 + i)
        ranges = [(0, min(int(budget.cds_start), n))]
        if n > int(budget.cds_start) + int(budget.cds_end):
            ranges.append((n - int(budget.cds_end), n))
        new = shuffle_codons(codons, ranges, rng)
        add_row(global_rows, i, row, "global_shuffle", new,
                {"codon_index": -1, "window": "all", "ref_codon": "", "alt_codon": "",
                 "aa_ref": "", "aa_alt": "", "effect": "order"})
        # random synonymous replacement, several replicates
        for rep in range(args.reps):
            rng = random.Random(args.seed + 9000 + 31 * i + rep)
            new = _replace_codons(codons, modeled, usage, "random_syn", rng)
            add_row(global_rows, i, row, f"global_random_syn_rep{rep}", new,
                    {"codon_index": -1, "window": "all", "ref_codon": "", "alt_codon": "",
                     "aa_ref": "", "aa_alt": "", "effect": "random_syn"})
        # codon ramp: first 30 modelled codons
        ramp_idx = modeled[: min(30, len(modeled))]
        for name, mode in (("ramp_optimal", "optimal"), ("ramp_rare", "rare")):
            new = _replace_codons(codons, ramp_idx, usage, mode)
            add_row(global_rows, i, row, name, new,
                    {"codon_index": -1, "window": "start", "ref_codon": "", "alt_codon": "",
                     "aa_ref": "", "aa_alt": "", "effect": mode})

        # one replacement per modelled codon (maximal synonymous change)
        for j in modeled:
            ref = codons[j]
            alt = usage.max_change(ref)
            if alt == ref:
                continue
            new = list(codons)
            new[j] = alt
            aa_ref, aa_alt, effect = mutation_effect(ref, alt)
            position_rows.append({
                "tx_id": f"{row.gene}::pos{j}",
                "gene": row.gene,
                "variant": f"pos_{j}",
                "ref_idx": i,
                "utr5_sequence": row.utr5_sequence,
                "cds_sequence": "".join(new),
                "utr3_sequence": row.utr3_sequence,
                "abundance": float(row.abundance),
                "pair_id": args.pair_id,
                "codon_index": j,
                "window": windows[j],
                "ref_codon": ref,
                "alt_codon": alt,
                "aa_ref": aa_ref,
                "aa_alt": aa_alt,
                "effect": effect,
                "w_ref": usage.rank(ref),
                "w_alt": usage.rank(alt),
                "is_opt_ref": bool(usage.is_opt[CODON_INDEX[ref]]),
                "is_opt_alt": bool(usage.is_opt[CODON_INDEX[alt]]),
                "usage_class_ref": usage.usage_class(ref),
                "usage_class_alt": usage.usage_class(alt),
            })

        # all synonymous alternatives at selected positions (first 20 + last 10)
        selected = sorted(set(modeled[:20] + modeled[-10:]))
        for j in selected:
            ref = codons[j]
            if ref in STOP_CODONS:
                continue
            for alt in SYNONYMS[ref]:
                if alt == ref:
                    continue
                new = list(codons)
                new[j] = alt
                aa_ref, aa_alt, effect = mutation_effect(ref, alt)
                family_rows.append({
                    "tx_id": f"{row.gene}::fam{j}::{alt}",
                    "gene": row.gene,
                    "variant": f"family_{j}_{alt}",
                    "ref_idx": i,
                    "utr5_sequence": row.utr5_sequence,
                    "cds_sequence": "".join(new),
                    "utr3_sequence": row.utr3_sequence,
                    "abundance": float(row.abundance),
                    "pair_id": args.pair_id,
                    "codon_index": j,
                    "window": windows[j],
                    "ref_codon": ref,
                    "alt_codon": alt,
                    "aa_ref": aa_ref,
                    "aa_alt": aa_alt,
                    "effect": effect,
                    "w_ref": usage.rank(ref),
                    "w_alt": usage.rank(alt),
                    "usage_class_ref": usage.usage_class(ref),
                    "usage_class_alt": usage.usage_class(alt),
                })

    for name, rows in (("global", global_rows), ("position", position_rows),
                       ("family", family_rows)):
        if not rows:
            continue
        df = pd.DataFrame(rows)
        pred = scorer.predict(df, freeze_context=args.freeze_context,
                              ref_context=ref_ctx[df["ref_idx"].to_numpy()])
        df["predicted_TE"] = pred
        df["te_ref"] = ref_te[df["ref_idx"].to_numpy()]
        df["delta_te"] = df["predicted_TE"] - df["te_ref"]
        df["abs_delta_te"] = df["delta_te"].abs()
        df = df.drop(columns=[c for c in ("utr5_sequence", "cds_sequence",
                                          "utr3_sequence") if c in df.columns])
        df.to_csv(out_path(args.out_dir, "codon", name, args.shard), sep="\t", index=False)
    print(f"[codon] {len(genes)} genes: {len(global_rows)} global, "
          f"{len(position_rows)} position, {len(family_rows)} family")


# --------------------------------------------------------------------------- #
# task: saturation
# --------------------------------------------------------------------------- #
def saturation_rows(gene: str, row, budget, ref_idx: int, pair_id: str) -> List[dict]:
    u5, cds, u3 = clean(row.utr5_sequence), clean(row.cds_sequence), clean(row.utr3_sequence)
    codons = split_codons(cds)
    n_cod = len(codons)
    modeled = modeled_codon_indices(n_cod, budget)
    rows: List[dict] = []
    seen = set()

    def add(region: str, pos: int, alt: str, window: str,
            codon_index: int = -1, codon_pos: int = -1,
            ref_codon: str = "", alt_codon: str = "") -> None:
        key = (region, pos, alt)
        if key in seen:
            return
        seen.add(key)
        if region == "utr5":
            u5m = u5[:pos] + alt + u5[pos + 1:]
            aa_ref, aa_alt, effect = "", "", ("kozak" if pos >= max(0, min(len(u5), int(budget.utr5)) - 6) else "5utr")
        elif region == "cds":
            u5m = u5
            aa_ref, aa_alt, effect = mutation_effect(ref_codon, alt_codon)
        else:
            u5m = u5
            aa_ref, aa_alt, effect = "", "", "3utr"
        if region == "cds":
            cdsm = cds[:pos] + alt + cds[pos + 1:]
        else:
            cdsm = cds
        if region.startswith("utr3"):
            u3m = u3[:pos] + alt + u3[pos + 1:]
        else:
            u3m = u3
        rows.append({
            "tx_id": f"{gene}::sat::{region}::{pos}::{alt}",
            "gene": gene,
            "region": region,
            "window": window,
            "pos": pos,
            "ref_base": (u5 if region == "utr5" else cds if region == "cds" else u3)[pos],
            "alt_base": alt,
            "codon_index": codon_index,
            "codon_pos": codon_pos,
            "ref_codon": ref_codon,
            "alt_codon": alt_codon,
            "aa_ref": aa_ref,
            "aa_alt": aa_alt,
            "effect": effect,
            "ref_idx": ref_idx,
            "utr5_sequence": u5m,
            "cds_sequence": cdsm,
            "utr3_sequence": u3m,
            "abundance": float(row.abundance),
            "pair_id": pair_id,
        })

    # 5'UTR (modelled prefix)
    for pos in range(min(len(u5), int(budget.utr5))):
        ref = u5[pos]
        if ref not in BASES:
            continue
        for alt in BASES:
            if alt != ref:
                add("utr5", pos, alt, "5utr")

    # CDS (modelled codons)
    for j in modeled:
        ref_codon = codons[j]
        for k in range(3):
            pos = 3 * j + k
            if pos >= len(cds):
                continue
            ref = cds[pos]
            if ref not in BASES:
                continue
            for alt in BASES:
                if alt == ref:
                    continue
                alt_codon = ref_codon[:k] + alt + ref_codon[k + 1:]
                window = "all" if n_cod <= int(budget.cds_start) + int(budget.cds_end) else (
                    "start" if j < int(budget.cds_start) else "end")
                add("cds", pos, alt, window, j, k, ref_codon, alt_codon)

    # 3'UTR (first/last modelled blocks)
    for a, b in modeled_utr_ranges(len(u3), int(budget.utr3_start), int(budget.utr3_end)):
        for pos in range(a, b):
            ref = u3[pos]
            if ref not in BASES:
                continue
            window = "all" if len(u3) <= int(budget.utr3_start) + int(budget.utr3_end) else (
                "start" if pos < int(budget.utr3_start) else "end")
            for alt in BASES:
                if alt != ref:
                    add("utr3", pos, alt, window)

    return rows


def task_saturation(args, scorer: Scorer, all_genes: pd.DataFrame) -> None:
    genes = shard_frame(all_genes.iloc[: args.n_saturation].reset_index(drop=True),
                        args.shard, args.nshards)
    budget = scorer.cfg.data.mrnabert_budget
    all_out = []
    for i, row in genes.iterrows():
        ref_df = pd.DataFrame([{
            "tx_id": "ref::" + row.gene,
            "utr5_sequence": row.utr5_sequence,
            "cds_sequence": row.cds_sequence,
            "utr3_sequence": row.utr3_sequence,
            "abundance": float(row.abundance),
            "pair_id": args.pair_id,
        }])
        ref_te = float(scorer.predict(ref_df)[0])
        ref_ctx = scorer.dataset(ref_df).context
        rows = saturation_rows(row.gene, row, budget, i, args.pair_id)
        if args.sat_max_mutations and len(rows) > args.sat_max_mutations:
            rows = rows[: args.sat_max_mutations]
        df = pd.DataFrame(rows)
        pred = scorer.predict(df, freeze_context=args.freeze_context,
                              ref_context=np.repeat(ref_ctx, len(df), axis=0))
        df["te_ref"] = ref_te
        df["predicted_TE"] = pred
        df["delta_te"] = df["predicted_TE"] - ref_te
        df["abs_delta_te"] = df["delta_te"].abs()
        all_out.append(df)
        print(f"[saturation] {row.gene}: {len(df)} mutations")
    if all_out:
        out = pd.concat(all_out, ignore_index=True)
        out = out.drop(columns=[c for c in ("utr5_sequence", "cds_sequence",
                                            "utr3_sequence") if c in out.columns])
        out.to_csv(out_path(args.out_dir, "saturation", "saturation", args.shard),
                   sep="\t", index=False)
        print(f"[saturation] wrote {len(out)} rows")


# --------------------------------------------------------------------------- #
# task: summarize
# --------------------------------------------------------------------------- #
def _read_concat(pattern: str) -> pd.DataFrame:
    files = sorted(glob.glob(pattern))
    if not files:
        return pd.DataFrame()
    return pd.concat([pd.read_csv(f, sep="\t") for f in files], ignore_index=True)


def _mean_abs(df: pd.DataFrame, by: Sequence[str], name: str) -> pd.DataFrame:
    return (df.assign(abs_delta_te=df["delta_te"].abs())
              .groupby(list(by), dropna=False)["abs_delta_te"]
              .agg(["mean", "median", "max", "count"])
              .rename(columns={"mean": f"{name}_mean_abs", "median": f"{name}_median_abs",
                               "max": f"{name}_max_abs", "count": "n"})
              .reset_index())


def task_summarize(args) -> None:
    out = args.out_dir
    summary_dir = os.path.join(out, "summary")
    fig_dir = os.path.join(out, "figures")
    os.makedirs(summary_dir, exist_ok=True)
    os.makedirs(fig_dir, exist_ok=True)

    region = _read_concat(os.path.join(out, "region", "*_region.tsv"))
    ref = _read_concat(os.path.join(out, "region", "*_ref_te.tsv"))
    cg = _read_concat(os.path.join(out, "codon", "*_global.tsv"))
    cp = _read_concat(os.path.join(out, "codon", "*_position.tsv"))
    cf = _read_concat(os.path.join(out, "codon", "*_family.tsv"))
    sat = _read_concat(os.path.join(out, "saturation", "*_saturation.tsv"))

    # ---- region ----
    if not region.empty:
        rs = (region.assign(abs_delta_te=region["delta_te"].abs())
              .groupby("region")["delta_te"]
              .agg(mean_delta="mean", median_delta="median", sd_delta="std",
                   n="count", mean_abs=lambda x: np.mean(np.abs(x)),
                   median_abs=lambda x: np.median(np.abs(x)))
              .reindex(REGION_ORDER).dropna(subset=["n"]).reset_index())
        rs.to_csv(os.path.join(summary_dir, "region_summary.tsv"), sep="\t", index=False)

    # ---- codon ----
    if not cg.empty:
        cgsum = (cg.groupby("variant")["delta_te"]
                 .agg(mean_delta="mean", median_delta="median", sd_delta="std", n="count",
                      mean_abs=lambda x: np.mean(np.abs(x)))
                 .reset_index())
        cgsum.to_csv(os.path.join(summary_dir, "codon_global_summary.tsv"), sep="\t", index=False)
    if not cp.empty:
        _mean_abs(cp, ["window", "usage_class_ref"], "codonpos").to_csv(
            os.path.join(summary_dir, "codon_by_usage.tsv"), sep="\t", index=False)
        _mean_abs(cp, ["aa_ref"], "codonpos").to_csv(
            os.path.join(summary_dir, "codon_by_aa.tsv"), sep="\t", index=False)
        _mean_abs(cp, ["ref_codon", "alt_codon", "aa_ref"], "codonpos").to_csv(
            os.path.join(summary_dir, "codon_by_codon_pair.tsv"), sep="\t", index=False)
        cp_bin = cp.copy()
        cp_bin["codon_bin"] = pd.cut(cp_bin["codon_index"], bins=10, labels=False)
        _mean_abs(cp_bin, ["window", "codon_bin"], "codonpos").to_csv(
            os.path.join(summary_dir, "codon_by_position.tsv"), sep="\t", index=False)
    if not cf.empty:
        _mean_abs(cf, ["ref_codon", "alt_codon", "aa_ref"], "family").to_csv(
            os.path.join(summary_dir, "codon_family_summary.tsv"), sep="\t", index=False)

    # ---- saturation ----
    if not sat.empty:
        _mean_abs(sat, ["region"], "sat").to_csv(
            os.path.join(summary_dir, "saturation_by_region.tsv"), sep="\t", index=False)
        _mean_abs(sat, ["effect"], "sat").to_csv(
            os.path.join(summary_dir, "saturation_by_effect.tsv"), sep="\t", index=False)
        cds_sat = sat[sat["region"] == "cds"]
        if not cds_sat.empty:
            _mean_abs(cds_sat, ["codon_pos"], "sat").to_csv(
                os.path.join(summary_dir, "saturation_by_codon_pos.tsv"), sep="\t", index=False)
        sat_bin = sat.copy()
        sat_bin["pos_bin"] = sat_bin.groupby("region")["pos"].transform(
            lambda x: pd.qcut(x.rank(method="first"), q=min(10, max(1, x.nunique())),
                              labels=False, duplicates="drop"))
        _mean_abs(sat_bin, ["region", "pos_bin"], "sat").to_csv(
            os.path.join(summary_dir, "saturation_by_position.tsv"), sep="\t", index=False)
        sat.sort_values("abs_delta_te", ascending=False).head(500).to_csv(
            os.path.join(summary_dir, "saturation_top_mutations.tsv"), sep="\t", index=False)
        _mean_abs(sat, ["gene"], "sat").to_csv(
            os.path.join(summary_dir, "saturation_by_gene.tsv"), sep="\t", index=False)

    # ---- gene level ----
    gl = pd.DataFrame()
    if not ref.empty:
        gl = ref.drop_duplicates("gene").set_index("gene")
        if not region.empty:
            per = (region.assign(abs_delta_te=region["delta_te"].abs())
                   .groupby("gene")["delta_te"]
                   .agg(region_mean_abs=lambda x: np.mean(np.abs(x)),
                        region_max_abs=lambda x: np.max(np.abs(x)),
                        region_mean_delta="mean", region_sd="std"))
            gl = gl.join(per, how="left")
            pivot = (region.assign(abs_delta_te=region["delta_te"].abs())
                     .pivot_table(index="gene", columns="region", values="abs_delta_te",
                                  aggfunc="mean")
                     .add_prefix("abs_"))
            gl = gl.join(pivot, how="left")
        if not cg.empty:
            pivot = (cg.pivot_table(index="gene", columns="variant", values="delta_te",
                                    aggfunc="mean").add_prefix("delta_"))
            gl = gl.join(pivot, how="left")
        if not sat.empty:
            per = (sat.groupby("gene")["delta_te"]
                   .agg(sat_mean_abs=lambda x: np.mean(np.abs(x)),
                        sat_max_abs=lambda x: np.max(np.abs(x)),
                        sat_mean_delta="mean"))
            gl = gl.join(per, how="left")
        gl = gl.reset_index()
        gl.to_csv(os.path.join(summary_dir, "gene_level.tsv"), sep="\t", index=False)
        num = [c for c in gl.columns if c not in ("gene", "tx_id")]
        corr = gl[num].corr(method="spearman")
        corr.to_csv(os.path.join(summary_dir, "gene_level_correlations.tsv"), sep="\t")

    _plot_overview(args, summary_dir, fig_dir, region, cg, cp, cf, sat,
                   gl if not gl.empty else ref)
    print(f"[summarize] outputs -> {summary_dir}, {fig_dir}")


def _plot_overview(args, summary_dir: str, fig_dir: str,
                   region: pd.DataFrame, cg: pd.DataFrame, cp: pd.DataFrame,
                   cf: pd.DataFrame, sat: pd.DataFrame, ref: pd.DataFrame) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 3, figsize=(17, 10))
    ax = axes.ravel()

    # A. region mean |delta TE|
    if not region.empty:
        s = (region.assign(a=region["delta_te"].abs()).groupby("region")["a"]
             .agg(["mean", "sem"]).reindex(REGION_ORDER).dropna())
        ax[0].barh(np.arange(len(s)), s["mean"], xerr=s["sem"], color="#4C72B0")
        ax[0].set_yticks(np.arange(len(s)))
        ax[0].set_yticklabels(s.index)
        ax[0].invert_yaxis()
        ax[0].set_xlabel("mean |ΔTE| (log2)")
        ax[0].set_title("A  Region shuffling")
    else:
        ax[0].text(0.5, 0.5, "no region data", ha="center")
        ax[0].axis("off")

    # B. signed delta distribution
    if not region.empty:
        groups = [region.loc[region["region"] == r, "delta_te"].dropna()
                  for r in REGION_ORDER if (region["region"] == r).any()]
        labels = [r for r in REGION_ORDER if (region["region"] == r).any()]
        ax[1].boxplot(groups, labels=labels, showfliers=False)
        ax[1].axhline(0, color="0.5", lw=0.8)
        ax[1].tick_params(axis="x", rotation=75)
        ax[1].set_ylabel("ΔTE (log2)")
        ax[1].set_title("B  Signed ΔTE")
    else:
        ax[1].text(0.5, 0.5, "no region data", ha="center")
        ax[1].axis("off")

    # C. global codon variants
    if not cg.empty:
        order = [v for v in [
            "global_optimal", "global_rare", "global_maxchange", "global_shuffle",
            "ramp_optimal", "ramp_rare",
        ] if (cg["variant"] == v).any()]
        groups = [cg.loc[cg["variant"] == v, "delta_te"].dropna() for v in order]
        ax[2].boxplot(groups, labels=order, showfliers=False)
        ax[2].axhline(0, color="0.5", lw=0.8)
        ax[2].tick_params(axis="x", rotation=60)
        ax[2].set_ylabel("ΔTE (log2)")
        ax[2].set_title("C  Global synonymous replacement")
    else:
        ax[2].text(0.5, 0.5, "no codon data", ha="center")
        ax[2].axis("off")

    # D. codon position effect
    if not cp.empty:
        d = cp.copy()
        d["codon_bin"] = pd.cut(d["codon_index"], bins=10, labels=False)
        d = (d.assign(a=d["delta_te"].abs())
             .groupby(["window", "codon_bin"])["a"].mean().reset_index())
        for w, sub in d.groupby("window"):
            ax[3].plot(sub["codon_bin"], sub["a"], marker="o", label=w)
        ax[3].set_xlabel("CDS position decile")
        ax[3].set_ylabel("mean |ΔTE|")
        ax[3].set_title("D  Position along CDS")
        ax[3].legend(frameon=False)
    else:
        ax[3].text(0.5, 0.5, "no codon-position data", ha="center")
        ax[3].axis("off")

    # E. saturation by effect
    if not sat.empty:
        e = (sat.assign(a=sat["delta_te"].abs()).groupby("effect")["a"]
             .agg(["mean", "sem"]).sort_values("mean"))
        ax[4].barh(np.arange(len(e)), e["mean"], xerr=e["sem"], color="#DD8452")
        ax[4].set_yticks(np.arange(len(e)))
        ax[4].set_yticklabels(e.index)
        ax[4].set_xlabel("mean |ΔTE|")
        ax[4].set_title("E  Saturation mutagenesis")
    else:
        ax[4].text(0.5, 0.5, "no saturation data", ha="center")
        ax[4].axis("off")

    # F. gene-level sensitivity vs TE
    if not ref.empty and "region_mean_abs" in ref.columns:
        d = ref.dropna(subset=["region_mean_abs", "te_ref"])
        sc = ax[5].scatter(d["te_ref"], d["region_mean_abs"], c=d["abundance"],
                           cmap="viridis", s=18, alpha=0.8)
        ax[5].set_xlabel("predicted TE (log2)")
        ax[5].set_ylabel("gene region sensitivity")
        ax[5].set_title("F  Gene-level sequence dependence")
        plt.colorbar(sc, ax=ax[5], label="log1p(abundance)")
    else:
        ax[5].text(0.5, 0.5, "no gene-level data", ha="center")
        ax[5].axis("off")

    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(fig_dir, f"fig4_sequence_attribution_overview.{ext}"),
                    dpi=300, bbox_inches="tight")
    plt.close(fig)


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--task", required=True,
                    choices=("region", "codon", "saturation", "summarize"))
    ap.add_argument("--out-dir", default=os.path.join(ROOT, "runs", "seq_attribution"))
    ap.add_argument("--data", default=os.path.join(ROOT, "data", "te_combined_pair_k3.tsv"))
    ap.add_argument("--run-dir", default=os.path.join(ROOT, "runs", "final_main_markers"))
    ap.add_argument("--pair-id", default="GSE104028|col0aseq")
    ap.add_argument("--n-region", type=int, default=200)
    ap.add_argument("--n-codon", type=int, default=60)
    ap.add_argument("--n-saturation", type=int, default=12)
    ap.add_argument("--sat-max-mutations", type=int, default=0,
                    help="cap mutations per gene (0 = all; useful for smoke tests)")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--threads", type=int, default=20)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--freeze-context", dest="freeze_context", action="store_true",
                    default=True)
    ap.add_argument("--no-freeze-context", dest="freeze_context", action="store_false")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    if args.smoke:
        args.n_region = min(args.n_region, 4)
        args.n_codon = min(args.n_codon, 3)
        args.n_saturation = min(args.n_saturation, 1)
        args.reps = min(args.reps, 2)
        args.batch_size = min(args.batch_size, 8)
        args.threads = min(args.threads, 8)
        if not args.sat_max_mutations:
            args.sat_max_mutations = 600
    return args


def main() -> None:
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    if args.task == "summarize":
        task_summarize(args)
        return
    scorer = Scorer(args.run_dir, device=args.device, batch_size=args.batch_size,
                    threads=args.threads)
    all_genes = load_genes(args.data, args.pair_id,
                           max(args.n_region, args.n_codon, args.n_saturation),
                           args.seed)
    print(f"[{args.task}] genes available: {len(all_genes)} "
          f"(region={args.n_region}, codon={args.n_codon}, sat={args.n_saturation})")
    if args.task == "region":
        task_region(args, scorer, all_genes)
    elif args.task == "codon":
        task_codon(args, scorer, all_genes)
    elif args.task == "saturation":
        task_saturation(args, scorer, all_genes)


if __name__ == "__main__":
    main()
