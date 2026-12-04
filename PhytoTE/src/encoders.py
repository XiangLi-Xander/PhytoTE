"""Sequence encoder.

A pretrained mRNABERT transformer reads region-aware tokens (UTRs as single
bases, CDS as codons). Its per-token outputs are then passed to a deep sequence
module (``lstm`` / ``cnn`` / ``transformer``) selected by ``model.seq_module``;
there is **no** linear projection of the pooled representation — the sequence
module produces ``z_seq`` directly, followed by masked mean pooling.

``MRNABERTEncoder.forward(batch) -> (B, d_model)``.
"""
from __future__ import annotations

from typing import Dict
import os

import torch
from torch import nn

from .data import N_REGIONS


def _masked_mean(h: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Mean of ``h`` (B, T, C) over positions with mask > 0."""
    m = mask.unsqueeze(-1)  # (B, T, 1)
    return (h * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)


class MRNABERTEncoder(nn.Module):
    """mRNABERT (fine-tuned/frozen) -> deep sequence module -> pooled z_seq."""

    def __init__(
        self,
        model_path: str,
        d_model: int,
        dropout: float,
        freeze: bool,
        seq_module: str = "lstm",
        load_pretrained_weights: bool = True,
    ):
        super().__init__()
        from transformers import AutoModel
        from transformers.models.bert.configuration_bert import BertConfig

        model_path = os.path.expanduser(model_path)
        config = BertConfig.from_pretrained(model_path)
        if load_pretrained_weights:
            self.bert = AutoModel.from_pretrained(
                model_path, config=config, trust_remote_code=True
            )
        else:
            # Checkpoints saved by this repo already contain every backbone
            # weight, so inference only needs the config + custom code +
            # tokenizer.  This lets the release ship without the 435 MB
            # pretrained ``pytorch_model.bin``.
            config._name_or_path = model_path
            self.bert = AutoModel.from_config(config, trust_remote_code=True)
        hidden = config.hidden_size
        self.region_embed = nn.Embedding(N_REGIONS + 1, hidden)
        self.dropout = nn.Dropout(dropout)
        self.freeze = freeze
        if freeze:
            for param in self.bert.parameters():
                param.requires_grad = False

        self.seq_module_name = seq_module.lower()
        if self.seq_module_name == "lstm":
            if d_model % 2 != 0:
                raise ValueError("d_model must be even for the bidirectional LSTM module.")
            self.seq_module: nn.Module = nn.LSTM(
                input_size=hidden,
                hidden_size=d_model // 2,
                num_layers=1,
                batch_first=True,
                bidirectional=True,
            )
        elif self.seq_module_name == "cnn":
            self.seq_module = nn.Sequential(
                nn.Conv1d(hidden, d_model, kernel_size=5, padding=2),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Conv1d(d_model, d_model, kernel_size=5, padding=2),
                nn.GELU(),
                nn.Dropout(dropout),
            )
        elif self.seq_module_name in ("none", "identity"):
            # Pointwise linear readout (no convolutions).
            self.seq_module = nn.Linear(hidden, d_model)
        elif self.seq_module_name == "transformer":
            if d_model != hidden:
                raise ValueError(
                    "the transformer sequence module keeps the BERT hidden size "
                    f"(d_model must equal {hidden}, got {d_model})."
                )
            layer = nn.TransformerEncoderLayer(
                d_model=hidden,
                nhead=8,
                dim_feedforward=hidden * 4,
                dropout=dropout,
                activation="gelu",
                batch_first=True,
            )
            self.seq_module = nn.TransformerEncoder(layer, num_layers=1)
        else:
            raise ValueError(
                f"Unknown seq_module '{seq_module}' (expected lstm|cnn|none|transformer)."
            )

    def _run_bert(self, ids: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        output = self.bert(input_ids=ids, attention_mask=mask)
        # mRNABERT's custom BertModel returns a tuple, HF returns ModelOutput.
        return output.last_hidden_state if hasattr(output, "last_hidden_state") else output[0]

    def _apply_seq_module(self, h: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        if self.seq_module_name in ("none", "identity"):
            return self.seq_module(h)
        if self.seq_module_name == "lstm":
            lengths = mask.sum(dim=1).long().clamp(min=1).cpu()
            packed = nn.utils.rnn.pack_padded_sequence(
                h, lengths, batch_first=True, enforce_sorted=False
            )
            out, _ = self.seq_module(packed)
            out, _ = nn.utils.rnn.pad_packed_sequence(
                out, batch_first=True, total_length=h.size(1)
            )
            return out
        if self.seq_module_name == "cnn":
            out = self.seq_module(h.transpose(1, 2))  # (B, C, T)
            return out.transpose(1, 2)
        # transformer
        return self.seq_module(h, src_key_padding_mask=(mask <= 0))

    def forward(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        region_ids = batch["region_ids"]
        mask = batch["bert_mask"]

        # Frozen-stage fast path: use precomputed backbone states if provided.
        cached = batch.get("bert_hidden")
        if cached is not None:
            hidden = cached
        else:
            ids = batch["bert_ids"]
            if self.freeze:
                with torch.no_grad():
                    hidden = self._run_bert(ids, mask).detach()
            else:
                hidden = self._run_bert(ids, mask)

        hidden = hidden + self.region_embed(region_ids)
        h = self._apply_seq_module(hidden, mask)
        z = _masked_mean(h, mask)
        return self.dropout(z)


def build_sequence_encoder(cfg) -> nn.Module:
    encoder = cfg.model.encoder.lower()
    if encoder != "mrnabert":
        raise ValueError(
            f"Unsupported encoder '{encoder}': only 'mrnabert' is available."
        )
    seq_module = cfg.model.get("seq_module", "lstm")
    return MRNABERTEncoder(
        model_path=cfg.model.mrnabert.path,
        d_model=cfg.model.d_model,
        dropout=cfg.model.dropout,
        freeze=bool(cfg.model.mrnabert.freeze),
        seq_module=seq_module,
        load_pretrained_weights=bool(
            cfg.model.mrnabert.get("load_pretrained_weights", True)
        ),
    )
