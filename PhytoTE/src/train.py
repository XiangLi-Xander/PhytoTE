"""Train PhytoTE.

Supports (all optional, config-driven):
  * two-stage freeze -> unfreeze of the mRNABERT backbone:
      - fixed: train.freeze_epochs (unfreeze at epoch freeze_epochs + 1)
      - auto:  train.freeze_mode=auto — keep the backbone frozen until the
        frozen-stage validation score saturates, then unfreeze. Saturation is
        "no improvement of at least train.freeze_min_delta for
        train.freeze_patience consecutive epochs, after train.freeze_min_epochs",
        with a safety cap at train.freeze_max_epochs. This is the recipe to use
        when swapping in a new training set: the unfreeze point is chosen from
        the data instead of being hard-coded.
  * discriminative learning rates (train.lr_backbone vs train.lr)
  * warmup + cosine LR schedule (train.scheduler: cosine, train.warmup_epochs);
    in auto mode the cosine decay only starts when the backbone is unfrozen and
    spans train.finetune_epochs
  * weight EMA (train.ema_decay)

Example:
    python -m src.train --config config/combined_mrnabert_v2_autou.yml --output_dir runs/combined_mrnabert_v2_autou
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from .config import load_config, to_plain
from .data import (
    DEFAULT_CONTEXT_SPEC,
    BERTCache,
    CachedBERTDataset,
    TEDataset,
    assign_splits,
    build_condition_vocab,
    compute_context_reference,
    compute_sample_weights,
    context_feature_names,
    load_dataframe,
    make_cached_collate,
    make_collate,
)
from .io_utils import get_tokenizer_vocab, move_batch, save_artifacts
from .losses import build_loss
from .markers import load_marker_features
from .metrics import regression_metrics
from .model import PhytoTE


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train PhytoTE")
    parser.add_argument("--config", default="config/default.yml")
    parser.add_argument("--encoder", choices=("mrnabert",))
    parser.add_argument("--output_dir")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch_size", type=int)
    parser.add_argument("--lr", type=float)
    parser.add_argument("--freeze_epochs", type=int)
    parser.add_argument("--freeze_mode", choices=("fixed", "auto"))
    parser.add_argument("--freeze_patience", type=int)
    parser.add_argument("--freeze_min_epochs", type=int)
    parser.add_argument("--data", help="Override data.path (training table)")
    parser.add_argument("--device")
    parser.add_argument("--no_amp", action="store_true")
    parser.add_argument(
        "--loss",
        help="Override train.loss (e.g. huber, mse_rank, batch_norm_mse, inv_r2)",
    )
    parser.add_argument(
        "--bert_cache",
        help="Directory with a frozen-BERT cache (index.npz + tokens.npy) for the frozen stage",
    )
    parser.add_argument(
        "--resume",
        help="Initialize model weights from this checkpoint before training (continue a run)",
    )
    return parser.parse_args()


def make_loader(df, cfg, vocab, mean, std, collate, batch_size, shuffle, num_workers,
                context_ref=None, condition_vocab=None, weights=None, marker_matrix=None):
    dataset = TEDataset(df, cfg, vocab=vocab, context_mean=mean, context_std=std,
                        context_ref=context_ref, condition_vocab=condition_vocab,
                        weights=weights, marker_matrix=marker_matrix)
    return dataset, DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        collate_fn=collate,
        drop_last=shuffle and len(dataset) > batch_size,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=num_workers > 0,
        prefetch_factor=4 if num_workers > 0 else None,
    )


def make_cached_loader(df, cfg, cache, mean, std, batch_size, shuffle, num_workers,
                       context_ref=None, condition_vocab=None, weights=None, marker_matrix=None):
    dataset = CachedBERTDataset(df, cache, cfg, context_mean=mean, context_std=std,
                                context_ref=context_ref, condition_vocab=condition_vocab,
                                weights=weights, marker_matrix=marker_matrix)
    return dataset, DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        collate_fn=make_cached_collate(),
        drop_last=shuffle and len(dataset) > batch_size,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=num_workers > 0,
        prefetch_factor=4 if num_workers > 0 else None,
    )


@torch.no_grad()
def predict_loader(model, loader, device):
    model.eval()
    preds, targets = [], []
    for batch in loader:
        batch = move_batch(batch, device)
        out = model(batch)
        preds.append(out.float().cpu().numpy())
        targets.append(batch["label"].float().cpu().numpy())
    return np.concatenate(targets), np.concatenate(preds)


class EMAModel:
    """Exponential moving average of model weights (buffers are copied).

    Only parameters with ``requires_grad=True`` are updated, so during the
    frozen stage the (unchanging) backbone is skipped entirely — a large saving.
    """

    def __init__(self, model, decay: float):
        self.decay = decay
        self.shadow = {k: v.detach().clone().float() for k, v in model.state_dict().items()}

    @torch.no_grad()
    def update(self, model) -> None:
        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            s = self.shadow[name]
            if p.dtype.is_floating_point:
                s.mul_(self.decay).add_(p.detach().float(), alpha=1.0 - self.decay)
            else:
                s.copy_(p)

    @torch.no_grad()
    def copy_to(self, model) -> None:
        target = model.state_dict()
        model.load_state_dict({k: v.to(target[k].dtype) for k, v in self.shadow.items()})


def cosine_lambda(warmup: int, total: int):
    def fn(epoch: int) -> float:
        if warmup > 0 and epoch < warmup:
            return float(epoch + 1) / warmup
        prog = (epoch - warmup) / max(1, total - warmup)
        prog = min(max(prog, 0.0), 1.0)
        return 0.5 * (1.0 + math.cos(math.pi * prog))
    return fn


class FreezeAwareCosine:
    """LR multiplier for the auto-freeze recipe.

    During the frozen stage the LR ramps up over ``warmup`` epochs and then
    holds at full strength (so it is always at 1.0 the moment the backbone is
    unfrozen, whenever that happens).  Once the backbone is unfrozen,
    ``start_decay`` is called and a cosine decay over ``finetune_epochs`` begins.
    """

    def __init__(self, warmup: int, total: int, finetune: int = 0):
        self.warmup = max(0, warmup)
        self.total = total
        self.finetune = int(finetune or 0)
        self.decay_start = None  # 0-based epoch index where decay begins

    def start_decay(self, unfreeze_epoch: int) -> None:
        self.decay_start = max(0, unfreeze_epoch - 1)

    def __call__(self, epoch: int) -> float:
        if self.warmup > 0 and epoch < self.warmup:
            return float(epoch + 1) / self.warmup
        if self.decay_start is None or epoch < self.decay_start:
            return 1.0
        window = self.finetune or max(1, self.total - self.decay_start)
        prog = (epoch - self.decay_start) / max(1, window)
        prog = min(max(prog, 0.0), 1.0)
        return 0.5 * (1.0 + math.cos(math.pi * prog))


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    if args.encoder:
        cfg.model.encoder = args.encoder
    if args.output_dir:
        cfg.output_dir = args.output_dir
    if args.seed is not None:
        cfg.seed = args.seed
    if args.epochs is not None:
        cfg.train.epochs = args.epochs
    if args.batch_size is not None:
        cfg.train.batch_size = args.batch_size
    if args.lr is not None:
        cfg.train.lr = args.lr
    if args.freeze_epochs is not None:
        cfg.train.freeze_epochs = args.freeze_epochs
    if args.freeze_mode is not None:
        cfg.train.freeze_mode = args.freeze_mode
    if args.freeze_patience is not None:
        cfg.train.freeze_patience = args.freeze_patience
    if args.freeze_min_epochs is not None:
        cfg.train.freeze_min_epochs = args.freeze_min_epochs
    if args.data:
        cfg.data.path = args.data
    if args.device:
        cfg.train.device = args.device
    if args.no_amp:
        cfg.train.amp = False
    if args.loss:
        cfg.train.loss = args.loss

    freeze_epochs = int(cfg.train.get("freeze_epochs", 0) or 0)
    warmup_epochs = int(cfg.train.get("warmup_epochs", 0) or 0)
    sched_name = str(cfg.train.get("scheduler", "plateau")).lower()
    ema_decay = float(cfg.train.get("ema_decay", 0.0) or 0.0)
    lr_backbone = float(cfg.train.get("lr_backbone", cfg.train.lr) or cfg.train.lr)

    # Metric used to select the best checkpoint / drive early stopping & the
    # plateau scheduler. Defaults to R^2 (the project objective).
    select_metric = str(cfg.train.get("select_metric", "r2") or "r2").lower()
    if select_metric not in ("r2", "spearman", "pearson"):
        raise ValueError(f"train.select_metric must be r2|spearman|pearson, got {select_metric!r}")

    freeze_mode = str(cfg.train.get("freeze_mode", "fixed") or "fixed").lower()
    if freeze_mode not in ("fixed", "auto"):
        raise ValueError(f"train.freeze_mode must be 'fixed' or 'auto', got {freeze_mode!r}")
    auto_freeze = freeze_mode == "auto"
    freeze_min_epochs = int(cfg.train.get("freeze_min_epochs", 0) or 0)
    freeze_patience = int(cfg.train.get("freeze_patience", 5) or 5)
    freeze_min_delta = float(cfg.train.get("freeze_min_delta", 1e-3) or 0.0)
    _fmax = cfg.train.get("freeze_max_epochs", None)
    freeze_max_epochs = int(_fmax) if _fmax is not None else None
    finetune_epochs = int(cfg.train.get("finetune_epochs", 0) or 0)
    # freeze-aware LR: hold full LR during the frozen stage, then cosine-decay
    # over `finetune_epochs` from the (auto or fixed) unfreeze epoch. Defaults on
    # for auto-freeze; can be enabled explicitly for a fixed unfreeze schedule.
    freeze_aware = bool(cfg.train.get("freeze_aware_schedule", auto_freeze))

    set_seed(cfg.seed)
    device = torch.device(cfg.train.device if torch.cuda.is_available() else "cpu")
    use_amp = bool(cfg.train.amp) and device.type == "cuda"
    print(
        f"[train] encoder={cfg.model.encoder} seq_module={cfg.model.get('seq_module','cnn')} "
        f"loss={cfg.train.get('loss','mse')} select={select_metric} "
        f"device={device} amp={use_amp} scheduler={sched_name} freeze_mode={freeze_mode} "
        f"freeze_epochs={freeze_epochs} warmup={warmup_epochs} ema={ema_decay}"
    )
    if auto_freeze:
        print(
            f"[train] auto-freeze: min_epochs={freeze_min_epochs} patience={freeze_patience} "
            f"min_delta={freeze_min_delta} max_epochs={freeze_max_epochs} "
            f"finetune_epochs={finetune_epochs} epochs_cap={cfg.train.epochs}"
        )

    df = assign_splits(load_dataframe(cfg.data.path, for_training=True), cfg, cfg.seed)
    split_col = cfg.data.split_column
    for name in ("train", "valid", "test"):
        if (df[split_col] == name).sum() == 0:
            raise ValueError(f"Split '{name}' is empty; check val_frac/test_frac.")
    print(
        "[train] rows: "
        + ", ".join(f"{n}={int((df[split_col] == n).sum())}" for n in ("train", "valid", "test"))
    )

    # Optional condition ids for the condition-aware recipe.
    condition_vocab = None
    if bool(cfg.model.get("use_condition", False)):
        condition_vocab = build_condition_vocab(df, cfg.data.get("condition_column"))
        if condition_vocab is None:
            raise ValueError(
                "model.use_condition=true but data.condition_column is missing or not in the data"
            )
        cfg.data.n_conditions = len(condition_vocab)
        print(f"[train] conditions={len(condition_vocab)} "
              f"dim={int(cfg.model.get('condition_dim', 64))} "
              f"column={cfg.data.get('condition_column')}")

    vocab = get_tokenizer_vocab(cfg)
    collate = make_collate()

    feature_set = cfg.data.get("context_features", "default")
    spec_path = cfg.data.get("context_features_file", DEFAULT_CONTEXT_SPEC)
    train_df = df[df[split_col] == "train"].reset_index(drop=True)
    context_ref = compute_context_reference(train_df, feature_set, spec_path)
    if context_ref is not None:
        names = context_feature_names(feature_set, spec_path)
        print(f"[train] context_features={feature_set} ({len(names)} feats): {names}")

    # Optional per-sample weights (abundance bin-balance / inverse), fit on train.
    train_weights = compute_sample_weights(train_df, cfg)
    if train_weights is not None:
        print(f"[train] weight_scheme={cfg.data.get('weight_scheme')} "
              f"mean={train_weights.mean():.3f} min={train_weights.min():.3f} "
              f"max={train_weights.max():.3f}")

    # Optional condition-level translation-marker features. Fitted on the TRAIN
    # conditions only; they replace the learned condition embedding and, being
    # measured values, transfer to conditions never seen during training.
    marker_features = None
    train_marker = val_marker = test_marker = None
    if bool(cfg.model.get("use_markers", False)):
        cond_col = cfg.data.get("condition_column", "pair_id")
        if cond_col not in df.columns:
            raise ValueError(
                "model.use_markers=true but data.condition_column is absent from the data"
            )
        marker_features = load_marker_features(cfg)
        marker_features.fit(train_df[cond_col].astype(str))
        train_marker = marker_features.transform(train_df[cond_col].astype(str))
        valid_df = df[df[split_col] == "valid"].reset_index(drop=True)
        test_df = df[df[split_col] == "test"].reset_index(drop=True)
        val_marker = marker_features.transform(valid_df[cond_col].astype(str))
        test_marker = marker_features.transform(test_df[cond_col].astype(str))
        cfg.model.marker_dim = int(marker_features.n_components)
        print(f"[train] markers={len(marker_features.markers)} genes -> "
              f"{marker_features.n_components} PCs; unmatched train conditions="
              f"{marker_features.n_missing_conditions_}")

    train_ds, train_loader = make_loader(
        train_df,
        cfg, vocab, None, None, collate,
        cfg.train.batch_size, True, cfg.train.num_workers, context_ref=context_ref,
        condition_vocab=condition_vocab, weights=train_weights, marker_matrix=train_marker,
    )
    mean, std = train_ds.context_mean, train_ds.context_std
    _, val_loader = make_loader(
        df[df[split_col] == "valid"].reset_index(drop=True),
        cfg, vocab, mean, std, collate, cfg.train.batch_size, False, cfg.train.num_workers,
        context_ref=context_ref, condition_vocab=condition_vocab, marker_matrix=val_marker,
    )
    _, test_loader = make_loader(
        df[df[split_col] == "test"].reset_index(drop=True),
        cfg, vocab, mean, std, collate, cfg.train.batch_size, False, cfg.train.num_workers,
        context_ref=context_ref, condition_vocab=condition_vocab, marker_matrix=test_marker,
    )

    # Frozen-stage BERT cache: reuse precomputed backbone states so the frozen
    # stage does not re-run mRNABERT every epoch (see scripts/build_bert_cache.py).
    # Only valid for the pretrained backbone; ignored after unfreezing.
    cache_dir = args.bert_cache or cfg.data.get("bert_cache")
    cache_ready = False
    train_loader_cache = val_loader_cache = None
    cache_ok = bool(cfg.model.mrnabert.get("pretrained", True)) or bool(
        cfg.data.get("bert_cache_allow_random", False))
    if cache_dir and cache_ok and os.path.isdir(str(cache_dir)):
        cache = BERTCache(str(cache_dir),
                          in_ram=bool(cfg.data.get("bert_cache_in_ram", False)))
        missing = [t for t in df["tx_id"].astype(str) if not cache.has(t)]
        if missing:
            print(f"[train] BERT cache at {cache_dir} misses {len(missing)} rows "
                  f"(e.g. {missing[:3]}); ignoring the cache.")
        else:
            valid_df = df[df[split_col] == "valid"].reset_index(drop=True)
            _, train_loader_cache = make_cached_loader(
                train_df, cfg, cache, mean, std, cfg.train.batch_size, True,
                cfg.train.num_workers, context_ref=context_ref,
                condition_vocab=condition_vocab, weights=train_weights,
                marker_matrix=train_marker)
            _, val_loader_cache = make_cached_loader(
                valid_df, cfg, cache, mean, std, cfg.train.batch_size, False,
                cfg.train.num_workers, context_ref=context_ref,
                condition_vocab=condition_vocab, marker_matrix=val_marker)
            cache_ready = True
            print(f"[train] BERT cache enabled: {cache_dir} "
                  f"({len(cache)} rows, t_max={cache.t_max}); frozen stage skips the backbone.")
    elif cache_dir:
        print(f"[train] BERT cache not used (dir={cache_dir}, "
              f"pretrained={bool(cfg.model.mrnabert.get('pretrained', True))}).")

    model = PhytoTE(cfg).to(device)
    if args.resume:
        state = torch.load(args.resume, map_location=device)
        model.load_state_dict(state)
        print(f"[train] resumed weights from {args.resume}")
    backbone = (list(model.seq_encoder.bert.parameters())
                if getattr(model, "seq_encoder", None) is not None else [])
    backbone_ids = {id(p) for p in backbone}
    head = [p for p in model.parameters() if id(p) not in backbone_ids]
    start_frozen = auto_freeze or freeze_epochs > 0
    if start_frozen:
        for p in backbone:
            p.requires_grad = False
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_total = sum(p.numel() for p in model.parameters())
    print(f"[train] parameters: trainable={n_trainable/1e6:.2f}M total={n_total/1e6:.2f}M")

    optimizer = torch.optim.AdamW(
        [
            {"params": backbone, "lr": lr_backbone},
            {"params": head, "lr": cfg.train.lr},
        ],
        weight_decay=cfg.train.weight_decay,
    )
    lr_lambda = None
    if sched_name == "cosine":
        if freeze_aware:
            lr_lambda = FreezeAwareCosine(warmup_epochs, cfg.train.epochs, finetune_epochs)
        else:
            lr_lambda = cosine_lambda(warmup_epochs, cfg.train.epochs)
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    else:
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="max", factor=0.5, patience=max(2, cfg.train.patience // 2)
        )
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)
    loss_fn = build_loss(cfg)
    ema = EMAModel(model, ema_decay) if ema_decay > 0 else None

    history = []
    best_score = -float("inf")
    best_spearman = -float("inf")
    epochs_without_improvement = 0
    frozen_stage = start_frozen
    # In fixed mode the unfreeze epoch is known up front; in auto mode it is set
    # once the frozen stage saturates.
    freeze_at = None if auto_freeze else (freeze_epochs + 1 if freeze_epochs > 0 else None)
    frozen_best = -float("inf")
    frozen_plateau = 0
    run_info = {"freeze_mode": freeze_mode, "unfreeze_epoch": None}
    os.makedirs(cfg.output_dir, exist_ok=True)

    def save_best(score, metrics, epoch, weights):
        meta = {
            "config": to_plain(cfg),
            "encoder": cfg.model.encoder,
            "seq_module": cfg.model.get("seq_module", "cnn"),
            "context_feature_names": context_feature_names(feature_set, spec_path),
            "context_feature_set": feature_set,
            "context_mean": mean.tolist(),
            "context_std": std.tolist(),
            "context_cai_w": (None if not context_ref else context_ref.get("cai_w")),
            "context_is_opt": (None if not context_ref else context_ref.get("is_opt")),
            "val_metrics": metrics,
            "epoch": epoch,
            "freeze_mode": run_info["freeze_mode"],
            "unfreeze_epoch": run_info["unfreeze_epoch"],
            **({} if marker_features is None else marker_features.to_meta()),
        }
        backup = None
        if weights is not None:  # save EMA weights
            backup = {k: v.detach().clone() for k, v in model.state_dict().items()}
            model.load_state_dict(weights)
        save_artifacts(cfg.output_dir, model, meta)
        if backup is not None:
            model.load_state_dict(backup)

    for epoch in range(1, cfg.train.epochs + 1):
        if frozen_stage and freeze_at is not None and epoch == freeze_at:
            frozen_path = os.path.join(cfg.output_dir, "frozen.pt")
            torch.save(model.state_dict(), frozen_path)
            print(f"[train] saved pre-unfreeze weights -> {frozen_path}")
            for p in backbone:
                p.requires_grad = True
            frozen_stage = False
            epochs_without_improvement = 0
            run_info["unfreeze_epoch"] = epoch
            if freeze_aware and lr_lambda is not None:
                lr_lambda.start_decay(epoch)
            print(f"[train] epoch {epoch}: unfreezing mRNABERT backbone")
        model.train()
        start = time.time()
        running = 0.0
        use_cache_stage = cache_ready and frozen_stage
        train_batches = train_loader_cache if use_cache_stage else train_loader
        val_batches = val_loader_cache if use_cache_stage else val_loader
        for batch in train_batches:
            batch = move_batch(batch, device)
            optimizer.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=use_amp):
                output = model(batch)
                loss = loss_fn(output, batch["label"], batch.get("weight"))
            scaler.scale(loss).backward()
            if cfg.train.grad_clip:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.train.grad_clip)
            scaler.step(optimizer)
            scaler.update()
            if ema is not None:
                ema.update(model)
            running += loss.item() * batch["label"].size(0)

        train_loss = running / len(train_ds)
        val_target, val_pred = predict_loader(model, val_batches, device)
        val_metrics = regression_metrics(val_target, val_pred)
        best_spearman = max(best_spearman, val_metrics["spearman"])
        score = val_metrics[select_metric]
        chosen = "raw"
        ema_metrics = None
        if ema is not None:
            backup = {k: v.detach().clone() for k, v in model.state_dict().items()}
            ema.copy_to(model)
            ema_metrics = regression_metrics(*predict_loader(model, val_batches, device))
            model.load_state_dict(backup)
            if ema_metrics[select_metric] > score:
                score = ema_metrics[select_metric]
                chosen = "ema"

        if sched_name == "cosine":
            scheduler.step()
        else:
            scheduler.step(val_metrics[select_metric])

        history.append({"epoch": epoch, "train_loss": train_loss, "chosen": chosen,
                        "stage": ("frozen" if frozen_stage else "finetune"),
                        **{f"raw_{k}": v for k, v in val_metrics.items()},
                        **({f"ema_{k}": v for k, v in ema_metrics.items()} if ema_metrics else {})})
        extra = (f" ema_spearman={ema_metrics['spearman']:.4f}" if ema_metrics else "")
        print(
            f"[epoch {epoch:3d}] loss={train_loss:.4f} "
            f"val_mse={val_metrics['mse']:.4f} "
            f"val_rmse={val_metrics['rmse']:.4f} "
            f"val_mae={val_metrics['mae']:.4f} "
            f"val_pearson={val_metrics['pearson']:.4f} "
            f"val_spearman={val_metrics['spearman']:.4f} "
            f"val_r2={val_metrics['r2']:.4f}{extra} best={chosen} ({time.time()-start:.1f}s)"
        )

        if score > best_score + 1e-5:
            best_score = score
            epochs_without_improvement = 0
            weights = None
            metrics = val_metrics
            if chosen == "ema":
                weights = {k: v.to(model.state_dict()[k].dtype) for k, v in ema.shadow.items()}
                metrics = ema_metrics
            save_best(score, metrics, epoch, weights)
        else:
            epochs_without_improvement += 1

        if auto_freeze and frozen_stage:
            # Saturation detection for the frozen stage: unfreeze once the
            # validation score has not improved by >= freeze_min_delta for
            # freeze_patience consecutive epochs (or the freeze cap is hit).
            if score > frozen_best + freeze_min_delta:
                frozen_best = score
                frozen_plateau = 0
            else:
                frozen_best = max(frozen_best, score)
                frozen_plateau += 1
            capped = freeze_max_epochs is not None and epoch >= freeze_max_epochs
            if epoch >= freeze_min_epochs and (frozen_plateau >= freeze_patience or capped):
                freeze_at = epoch + 1
                reason = "cap reached" if capped and frozen_plateau < freeze_patience else f"plateau={frozen_plateau}"
                print(
                    f"[train] frozen stage saturated at epoch {epoch} "
                    f"(best={frozen_best:.4f}, {reason}); unfreezing at epoch {freeze_at}"
                )

        # Early stopping is suspended during the frozen stage for freeze-aware
        # runs (we are deliberately waiting for the unfreeze); legacy fixed runs
        # keep their old behaviour of stopping throughout.
        if (not freeze_aware or not frozen_stage) and epochs_without_improvement >= cfg.train.patience:
            print(f"[train] early stopping at epoch {epoch}")
            break

    with open(os.path.join(cfg.output_dir, "history.json"), "w", encoding="utf-8") as handle:
        json.dump(history, handle, indent=2)

    # Final (raw) weights, independent of which epoch was selected as best.
    # Useful for comparing parameter drift between the frozen and fine-tuned
    # stages with scripts/compare_checkpoints.py.
    last_path = os.path.join(cfg.output_dir, "last.pt")
    torch.save(model.state_dict(), last_path)
    print(f"[train] saved final weights -> {last_path}")

    summary = {
        "loss": str(cfg.train.get("loss", "mse") or "mse").lower(),
        "select_metric": select_metric,
        "best_val_score": best_score,
        "best_val_spearman": best_spearman,
        "freeze_mode": freeze_mode,
        "freeze_aware_schedule": freeze_aware,
        "configured_freeze_epochs": freeze_epochs,
        "unfreeze_epoch": run_info["unfreeze_epoch"],
        "finetune_epochs": finetune_epochs,
        "epochs_run": history[-1]["epoch"] if history else 0,
    }
    with open(os.path.join(cfg.output_dir, "train_summary.json"), "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    print(f"[train] summary: {summary}")

    # Test metrics for the final weights (before loading best.pt below), so the
    # effect of fine-tuning can be compared with the best-checkpoint metrics.
    last_target, last_pred = predict_loader(model, test_loader, device)
    last_test_metrics = regression_metrics(last_target, last_pred)
    with open(os.path.join(cfg.output_dir, "test_metrics_last.json"), "w", encoding="utf-8") as handle:
        json.dump(last_test_metrics, handle, indent=2)
    print(f"[test:last] {last_test_metrics}")

    state = torch.load(os.path.join(cfg.output_dir, "best.pt"), map_location=device)
    model.load_state_dict(state)
    test_target, test_pred = predict_loader(model, test_loader, device)
    test_metrics = regression_metrics(test_target, test_pred)
    with open(os.path.join(cfg.output_dir, "test_metrics.json"), "w", encoding="utf-8") as handle:
        json.dump(test_metrics, handle, indent=2)
    print(f"[test] {test_metrics}")
    print(f"[train] best val {select_metric}={best_score:.4f}; artifacts in {cfg.output_dir}")


if __name__ == "__main__":
    main()
