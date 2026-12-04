"""PhytoTE model: sequence tower + expression/context tower -> scalar TE."""
from __future__ import annotations

from typing import Dict

import torch
from torch import nn

from .data import context_feature_names
from .encoders import build_sequence_encoder


class PhytoTE(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.encoder_name = cfg.model.encoder.lower()
        # Ablation switch: drop the whole sequence tower (no mRNA sequence input).
        # The model then relies only on the context tower + condition markers.
        self.use_sequence = bool(cfg.model.get("use_sequence", True))
        self.seq_encoder = build_sequence_encoder(cfg) if self.use_sequence else None

        d_model = cfg.model.d_model
        self.d_model = d_model
        hidden = cfg.model.fusion.hidden
        dropout = cfg.model.dropout

        # Ablation switch: drop the context (handcrafted-feature) tower.
        self.use_context = bool(cfg.model.get("use_context", True))
        context_dim = len(
            context_feature_names(
                cfg.data.get("context_features", "default"),
                cfg.data.get("context_features_file"),
            )
        )
        self.ctx_mlp = (
            nn.Sequential(
                nn.Linear(context_dim, hidden),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden, d_model),
            )
            if self.use_context
            else None
        )

        # Optional condition embedding (single-output + condition-aware recipe).
        self.use_condition = bool(cfg.model.get("use_condition", False))
        self.condition_dim = int(cfg.model.get("condition_dim", 64))
        if self.use_condition:
            n_conditions = int(cfg.data.get("n_conditions", 0))
            self.cond_embed = nn.Embedding(n_conditions + 1, self.condition_dim)  # 0 = unknown
        else:
            self.cond_embed = None

        # Optional condition-level translation-marker scores (PCA of marker TPM).
        # These are meant to replace the learned condition embedding: they are
        # available for conditions never seen during training.
        self.use_markers = bool(cfg.model.get("use_markers", False))
        self.marker_dim = int(cfg.model.get("marker_dim", 0)) if self.use_markers else 0
        self.marker_dropout = (
            nn.Dropout(dropout) if self.use_markers and self.marker_dim > 0 else None
        )

        fusion_in = 2 * d_model + (self.condition_dim if self.use_condition else 0)
        fusion_in += self.marker_dim

        self.fusion = nn.Sequential(
            nn.LayerNorm(fusion_in),
            nn.Linear(fusion_in, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden // 2),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.head = nn.Linear(hidden // 2, 1)

    def forward(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        if self.seq_encoder is not None:
            z_seq = self.seq_encoder(batch)
        else:
            # No-sequence ablation: a constant (zero) sequence vector.
            ref = batch["context"]
            z_seq = torch.zeros(ref.size(0), self.d_model, dtype=ref.dtype, device=ref.device)
        if self.use_context and self.ctx_mlp is not None:
            z_ctx = self.ctx_mlp(batch["context"])
        else:
            z_ctx = torch.zeros_like(z_seq)
        feats = [z_seq, z_ctx]
        if self.use_condition and self.cond_embed is not None:
            cond = batch.get("condition_id")
            if cond is None:
                cond = torch.zeros(z_seq.size(0), dtype=torch.long, device=z_seq.device)
            feats.append(self.cond_embed(cond))
        if self.use_markers and self.marker_dim > 0:
            marker = batch.get("marker_feats")
            if marker is None:
                marker = torch.zeros(
                    z_seq.size(0), self.marker_dim, dtype=z_seq.dtype, device=z_seq.device
                )
            if self.marker_dropout is not None:
                marker = self.marker_dropout(marker.float()).to(z_seq.dtype)
            feats.append(marker)
        h = self.fusion(torch.cat(feats, dim=-1))
        return self.head(h).squeeze(-1)

    def trainable_parameters(self):
        return (p for p in self.parameters() if p.requires_grad)
