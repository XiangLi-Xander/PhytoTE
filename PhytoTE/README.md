# PhytoTE

**Matrix → matrix translation-efficiency (TE) prediction for plants.**

Feed a **gene × condition TPM matrix + mRNA sequences**, get back a
**gene × condition predicted-TE matrix** (values in `log2(TE)`).

The model is species-agnostic: it never sees a species label. The condition is
represented by a **translation-marker panel** — the RNA-seq TPM of 29 conserved,
non-ribosomal translation-related genes, reduced with PCA — which replaces a
learned condition embedding so the model can score **conditions and species that
were never seen in training**.

This repository is self-contained: it vendors the PhytoTE model code under
`src/` and does not import from the `PhytoTE` repo at runtime.

---

## Highlights

- **Matrix interface** — cell-wise inference, numerically identical to running
  PhytoTE per (gene, condition) cell.
- **Transferable condition feature** — measured marker-panel TPM (PCA-8) instead
  of a learned condition embedding, enabling zero-shot transfer.
- **Species-agnostic** — one model across ten organism labels (nine species).
- **Reproducible pipeline** — dataset builders, training, component ablations,
  leave-one-species-out evaluation, per-run reports and figure suites.

## Model

```
5'UTR / CDS / 3'UTR tokens ─► mRNABERT(frozen) + region_embed + CNN(k=5)×2 + masked-mean ─► z_seq(256)
context (8 features)       ─► MLP ─► z_ctx(256)
marker panel TPM           ─► log1p → z-score → PCA(8) ─► marker_vec(8)
concat(256+256+8 = 520)    ─► LayerNorm → MLP 520→256→128 ─► Linear(128→1) ─► log2(TE)
```

- **115.53 M parameters total, 1.55 M trainable** (mRNABERT backbone frozen).
- Token budgets: 5′UTR 150 / CDS start 220 + end 60 / 3′UTR first 40 + last 40.
- Context features (default 8): `log_abundance`, four log-lengths, three GC values.
- Objective: `mse_rank` = MSE + 0.5 × pairwise margin ranking.
- Optimiser: AdamW (head `lr=2e-4`, backbone `lr=1e-5`), weight decay 0.05,
  grad-clip 1.0, dropout 0.4, warmup 5 + cosine, EMA 0.999, early stopping on R².
- Full details: [`docs/ARCHITECTURE_markers.txt`](docs/ARCHITECTURE_markers.txt).

**Fine-tuned variant** — `config/finetune_main_markers.yml` resumes the main
checkpoint after its frozen-stage validation R² saturates and unfreezes the
mRNABERT backbone (head `lr=2e-4`, backbone `lr=1e-5`). It writes `last.pt`
plus `report/param_delta.summary.tsv`, a per-module parameter-drift table
comparing the starting checkpoint with the final fine-tuned weights.

## Repository layout

```
src/                          vendored model code (model / encoders / data / train / predict / markers / losses / metrics)
ptm/                          matrix I/O, cell-wise predictor, marker derivation
scripts/                      data builders, sequence scans, matrix predict, LOCO/LOSO evaluation, reporting
config/                       training configs (main, fine-tune, component ablations)
figs/                         Fig-3 panel suites (matrix model + LOSO scatters)
data/translation_panel/       curated 29-gene marker panel + per-species orthologs (tracked)
data/translation_markers.tsv  condition × marker TPM table (tracked)
docs/                         architecture notes
tools/download_diamond.sh     fetch DIAMOND (used for ortholog reciprocal best hits)
run_full.sh                   train the main model
run_finetune.sh               resume the main model → unfreeze mRNABERT → fine-tune
run_ablate_markers.sh         train the marker ablation
run_ablate_sequence.sh        train the no-sequence (abundance-only) ablation
run_remaining_1gpu.sh         train the expression ablation
run_loso.sh                   leave-one-species-out evaluation (2-GPU work queue)
run_loco.sh                   leave-condition-out evaluation
_archive/                     archived experiments / one-off figure scripts (git-ignored)
```

## Install

```bash
conda create -n phytote python=3.10
conda activate phytote
pip install -r requirements.txt
bash tools/download_diamond.sh          # only needed to rebuild the marker orthologs
```

The runner scripts call `python` by default. If your environment is not
activated, pass the interpreter explicitly, e.g.
`PY=/path/to/env/bin/python bash run_finetune.sh`.

## Data

Large inputs are **not** committed (see `.gitignore`); provide them locally:

| path | content | how to obtain |
|---|---|---|
| `data/te_combined_pair_k3.tsv` | per-(gene, condition) training table | built from paired Ribo-seq/RNA-seq counts (`scripts/build_pair_dataset.py`, `scripts/build_combined_dataset.py`) |
| `data/bert_cache/` | frozen-backbone feature cache (`index.npz`, `tokens.npy`) | `scripts/build_bert_cache.py` |
| `data/ref/proteomes/`, `data/ref/gene_lengths/` | proteomes / gene lengths used for the marker TPM | see `data/translation_panel/README.md` |

Tracked (small): `data/translation_markers.tsv`, `data/translation_panel/`.

The current table has **555,032 rows** (per (gene, condition)) split into
train 388,824 / valid 83,161 / test 83,047, across **ten organism labels
(nine species)**: *A. thaliana*, *B. napus*, *G. max*, *S. lycopersicum*,
*O. sativa* (japonica + indica), *S. bicolor*, *Z. mays*, *T. aestivum*,
*C. reinhardtii*.

## Training

```bash
bash run_full.sh                 # main model -> runs/final_main_markers
```

Configs live in `config/`; the main one is `config/final_main_markers.yml`.

## Component ablations

Single-variable ablations, all sharing the main recipe:

| config | what it removes / changes |
|---|---|
| `config/ablate_context.yml` | the whole hand-crafted context tower (`use_context=false`) |
| `config/ablate_abundance.yml` | context reduced to abundance only (`abundance_only`) |
| `config/ablate_expression.yml` | context with abundance removed (`no_abundance`) |
| `config/ablate_markers.yml` | the 29-gene marker panel (`use_markers=false`) |
| `config/ablate_sequence.yml` | **all mRNA sequence information** (`use_sequence=false`) — abundance + markers only |

```bash
bash run_remaining_1gpu.sh       # ablate_expression
bash run_ablate_markers.sh       # ablate_markers
bash run_ablate_sequence.sh      # ablate_sequence
```

Two further variants were explored and **archived** (they are not part of the
current model or figures; see `_archive/`): `ablate_cnn` (`seq_module=none`) and
`ablate_mrnabert` (randomly-initialised backbone).

## Fine-tuning after the frozen stage saturates

The main model is trained with the mRNABERT backbone frozen. Once validation R²
stops improving (the main run peaks at epoch 35 and early-stops at 43), the
backbone can be unfrozen and fine-tuned from that checkpoint:

```bash
bash run_finetune.sh             # detached; log in runs/finetune_main_markers.run.log
FOREGROUND=1 bash run_finetune.sh
```

It resumes `runs/final_main_markers/best.pt` with
`config/finetune_main_markers.yml` (`freeze_epochs=0`, head `lr=2e-4`,
backbone `lr=1e-5`, 8 epochs, short warmup) and writes:

- `runs/finetune_main_markers/best.pt` — best validation checkpoint
- `runs/finetune_main_markers/last.pt` — final epoch weights
- `runs/finetune_main_markers/test_metrics.json` / `test_metrics_last.json`
- `runs/finetune_main_markers/report/param_delta.summary.tsv` — per-module
  parameter drift between the starting checkpoint and `last.pt`

`scripts/report_run.py` automatically disables the frozen-BERT cache when the
checkpoint's backbone was trained, so the report metrics use the fine-tuned
backbone rather than precomputed frozen features.

`figs/make_fig3.py --only finetune` renders `sfig3_S4_finetune_vs_main`
(absolute test scores plus Δ vs the frozen main model).

The same comparison can be run manually, e.g. to inspect individual tensors:

```bash
python scripts/compare_checkpoints.py \
    --before runs/final_main_markers/best.pt \
    --after  runs/finetune_main_markers/last.pt \
    --out    runs/finetune_main_markers/report/param_delta.tsv \
    --summary-json runs/finetune_main_markers/report/param_delta_summary.json
```

## Evaluation

**Leave-one-species-out (LOSO)** — hold out a whole species, train on the other
nine, predict the held-out species as a matrix:

```bash
bash run_loso.sh                                   # all species except ath/zma
HOLDOUT="osa osaind" bash run_loso.sh              # just the two rice labels
```

Folds are distributed over two GPUs through a shared work queue
(`scripts/eval_loso.py --shard k --nshards K`). Outputs: `runs/loso/*`,
plus `figures/fig3_mrnabert_te/fig3_C3_scatter_LOSO_*`.

**Leave-condition-out (LOCO)** — hold out whole conditions (zero-shot conditions):

```bash
python scripts/eval_loco.py --data data/te_combined_pair_k3.tsv --folds 0 --epochs 15
```

Metrics (overall and per species/condition): MSE, RMSE, MAE, Pearson, Spearman,
R² (`src/metrics.py`; per-run reports via `scripts/report_run.py`).

## Matrix→matrix inference

```bash
python scripts/predict_matrix.py \
    --output_dir runs/final_main_markers \
    --sequences sequences.tsv \
    --tpm tpm_matrix.tsv \
    --out te_matrix.tsv

# a new species: derive the marker panel from the matrix itself
python scripts/predict_matrix.py --output_dir runs/final_main_markers \
    --sequences my_seq.tsv --tpm my_tpm.tsv \
    --orthologs data/translation_panel/orthologs_all.tsv --species my_sp \
    --out te_matrix_new.tsv
```

- `sequences.tsv`: `tx_id, utr5_sequence, cds_sequence, utr3_sequence`
  (or `tx_id, tx_sequence, utr5_size, cds_size`).
- `tpm_matrix.tsv`: wide (gene × condition) or long (`--format long`).

## Marker panel

29 conserved, non-ribosomal translation-related *Arabidopsis* genes (UniProtKB/
Swiss-Prot + GO evidence), spanning initiation, elongation, termination, tRNA
charging and translational regulation; orthologs found by DIAMOND reciprocal
best hits in the other nine organism labels. Details in
[`data/translation_panel/README.md`](data/translation_panel/README.md).

## Notes

- Inference is cell-wise and numerically identical to running PhytoTE per cell;
  the added value is the matrix interface plus the transferable condition feature.
- The default gene-level splits keep a gene within one split; use `eval_loso.py`
  / `eval_loco.py` for honest zero-shot evaluation.
- The main model's frozen backbone is trained with the head only; the model
  saturates on validation R² after ~35 epochs.
