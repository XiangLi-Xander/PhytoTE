"""Configurable training losses for PhytoTE.

Every loss is a callable ``loss_fn(pred, target) -> 0-dim tensor`` where
``pred`` and ``target`` are float tensors of shape ``(B,)`` holding the
predicted and true ``log2(TE)``. The loss is selected with ``train.loss`` in
the YAML config (or the ``--loss`` CLI override in ``src.train``).

Implemented
-----------
mse              L2 - the historical baseline.
mae              L1.
huber            smooth-L1, robust to outliers (``train.huber_delta``).
log_cosh         ``log(cosh(e))``, smooth and robust.
ccc              ``1 - Lin's concordance`` (bias + correlation).
corr             ``1 - Pearson``.
mse_rank         MSE + ``rank_lambda`` * pairwise margin ranking. The ranking
                 term targets Spearman directly (``train.rank_lambda`` /
                 ``train.rank_margin``).
batch_norm_mse   ``SS_res / SS_tot`` within the batch (i.e. ``1 - R^2`` of the
                 batch). A stable, scale-free member of the R^2 family.
nb               Negative-binomial NLL. TE is a continuous ratio, so we use the
                 NB gamma-Poisson extension on the positive TE values:
                 ``y = 2**target``, ``mu = 2**pred``, dispersion
                 ``train.nb_dispersion`` (Var = mu + dispersion * mu^2). The
                 NB is the count distribution for over-dispersed RNA/Ribo-seq
                 counts; this is its continuous analogue.
mse_w            Weighted MSE; the per-sample weight comes from the batch
                 (``data.weight_scheme`` = inv_abundance | bin_balance). Equal
                 weight per abundance bin keeps low- and high-expression
                 samples on an even footing.
mse_w_corr       Weighted MSE + ``corr_lambda`` * (1 - weighted Pearson): pushes
                 error (R^2) and correlation (Pearson) together.

All arithmetic is done in float32 regardless of AMP autocast.
"""
from __future__ import annotations

from typing import Callable

import torch
import torch.nn.functional as F

_EPS = 1e-8


def _mse(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return F.mse_loss(pred, target)


def _mae(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return F.l1_loss(pred, target)


def _huber(pred: torch.Tensor, target: torch.Tensor, delta: float) -> torch.Tensor:
    diff = pred - target
    absd = diff.abs()
    quad = 0.5 * diff * diff
    lin = delta * (absd - 0.5 * delta)
    return torch.where(absd < delta, quad, lin).mean()


def _log_cosh(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    # Stable: log(cosh(x)) = |x| + log1p(exp(-2|x|)) - log(2).
    ad = (pred - target).abs()
    return (ad + torch.log1p(torch.exp(-2.0 * ad)) - 0.6931471805599453).mean()


def _pearson(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    p = pred - pred.mean()
    t = target - target.mean()
    denom = torch.sqrt((p * p).sum() * (t * t).sum()) + _EPS
    return (p * t).sum() / denom


def _corr_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return 1.0 - _pearson(pred, target)


def _ccc_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    mx = pred.mean()
    my = target.mean()
    vx = pred.var(unbiased=False)
    vy = target.var(unbiased=False)
    cov = ((pred - mx) * (target - my)).mean()
    ccc = 2.0 * cov / (vx + vy + (mx - my) ** 2 + _EPS)
    return 1.0 - ccc


def _mse_rank(
    pred: torch.Tensor, target: torch.Tensor, lam: float, margin: float
) -> torch.Tensor:
    """MSE plus a pairwise margin-ranking term over pairs with distinct targets."""
    mse = F.mse_loss(pred, target)
    dp = pred.unsqueeze(1) - pred.unsqueeze(0)  # (B, B): pred_i - pred_j
    dt = target.unsqueeze(1) - target.unsqueeze(0)
    mask = dt.abs() > _EPS
    if mask.any():
        rank = torch.relu(margin - dp * dt.sign())[mask].mean()
    else:
        rank = pred.new_zeros(())
    return mse + lam * rank


def _batch_norm_mse(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    ss_res = ((pred - target) ** 2).sum()
    ss_tot = ((target - target.mean()) ** 2).sum() + _EPS
    return ss_res / ss_tot


def _mse_w(pred: torch.Tensor, target: torch.Tensor, weight=None) -> torch.Tensor:
    err = (pred - target) ** 2
    if weight is None:
        return err.mean()
    w = weight
    return (w * err).sum() / (w.sum() + _EPS)


def _wpearson(pred: torch.Tensor, target: torch.Tensor, weight=None) -> torch.Tensor:
    if weight is None:
        return _pearson(pred, target)
    w = weight
    wsum = w.sum() + _EPS
    mp = (w * pred).sum() / wsum
    mt = (w * target).sum() / wsum
    p = pred - mp
    t = target - mt
    cov = (w * p * t).sum() / wsum
    vp = (w * p * p).sum() / wsum
    vt = (w * t * t).sum() / wsum
    return cov / (torch.sqrt(vp * vt) + _EPS)


def _mse_w_corr(pred: torch.Tensor, target: torch.Tensor, weight, lam: float) -> torch.Tensor:
    """Weighted MSE + lam * (1 - weighted Pearson): pushes error AND correlation."""
    return _mse_w(pred, target, weight) + lam * (1.0 - _wpearson(pred, target, weight))


def _nb(pred: torch.Tensor, target: torch.Tensor, dispersion: float) -> torch.Tensor:
    """Negative-binomial NLL on positive TE (continuous gamma-Poisson extension).

    ``y = 2**target`` (observed TE), ``mu = 2**pred`` (predicted TE). With size
    ``r = 1 / dispersion`` the NB has mean ``mu`` and variance ``mu + mu^2/r``.
    """
    y = torch.exp2(target).clamp_min(_EPS)
    mu = torch.exp2(pred).clamp(min=_EPS, max=1e6)
    r = 1.0 / max(dispersion, _EPS)
    nll = -(
        torch.lgamma(y + r)
        - torch.lgamma(torch.as_tensor(r, dtype=pred.dtype, device=pred.device))
        - torch.lgamma(y + 1.0)
        + r * torch.log(r / (r + mu))
        + y * torch.log(mu / (r + mu))
    )
    return nll.mean()


def build_loss(cfg) -> Callable[[torch.Tensor, torch.Tensor], torch.Tensor]:
    """Build the training loss selected by ``cfg.train.loss``."""
    train = cfg.train
    name = str(train.get("loss", "mse") or "mse").lower()

    def _wrap(fn) -> Callable:
        def loss(pred: torch.Tensor, target: torch.Tensor, weight=None) -> torch.Tensor:
            return fn(pred.float(), target.float())

        loss.__name__ = f"loss_{name}"
        return loss

    def _wrap_w(fn) -> Callable:
        def loss(pred: torch.Tensor, target: torch.Tensor, weight=None) -> torch.Tensor:
            w = None if weight is None else weight.float()
            return fn(pred.float(), target.float(), w)

        loss.__name__ = f"loss_{name}"
        return loss

    if name == "mse":
        return _wrap(_mse)
    if name == "mae":
        return _wrap(_mae)
    if name == "huber":
        delta = float(train.get("huber_delta", 1.0) or 1.0)
        return _wrap(lambda p, t: _huber(p, t, delta))
    if name == "log_cosh":
        return _wrap(_log_cosh)
    if name == "ccc":
        return _wrap(_ccc_loss)
    if name == "corr":
        return _wrap(_corr_loss)
    if name == "mse_rank":
        lam = float(train.get("rank_lambda", 1.0) or 0.0)
        margin = float(train.get("rank_margin", 0.0) or 0.0)
        return _wrap(lambda p, t: _mse_rank(p, t, lam, margin))
    if name == "batch_norm_mse":
        return _wrap(_batch_norm_mse)
    if name == "nb":
        disp = float(train.get("nb_dispersion", 1.0) or 1.0)
        return _wrap(lambda p, t: _nb(p, t, disp))
    if name == "mse_w":
        return _wrap_w(_mse_w)
    if name == "mse_w_corr":
        lam = float(train.get("corr_lambda", 1.0) or 0.0)
        return _wrap_w(lambda p, t, w: _mse_w_corr(p, t, w, lam))

    raise ValueError(
        f"Unknown train.loss '{name}'. Expected one of: mse, mae, huber, "
        "log_cosh, ccc, corr, mse_rank, batch_norm_mse, nb, mse_w, mse_w_corr."
    )


LOSS_NAMES = (
    "mse",
    "mae",
    "huber",
    "log_cosh",
    "ccc",
    "corr",
    "mse_rank",
    "batch_norm_mse",
    "nb",
    "mse_w",
    "mse_w_corr",
)
