from __future__ import annotations

import os

import torch
from torch import nn


class FallbackBiSequenceBlock(nn.Module):
    def __init__(self, dim: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.bigru = nn.GRU(dim, dim // 2, batch_first=True, bidirectional=True)
        self.proj = nn.Sequential(nn.Dropout(dropout), nn.Linear(dim, dim))
        self.backend = "fallback_bigru"

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        residual = x
        y = self.norm(x)
        if mask is not None:
            lengths = mask.sum(dim=1).clamp_min(1).cpu()
            packed = nn.utils.rnn.pack_padded_sequence(y, lengths, batch_first=True, enforce_sorted=False)
            packed_out, _ = self.bigru(packed)
            y, _ = nn.utils.rnn.pad_packed_sequence(packed_out, batch_first=True, total_length=x.shape[1])
        else:
            y, _ = self.bigru(y)
        return residual + self.proj(y)


class BiMambaBlock(nn.Module):
    """Bidirectional sequence block with configurable backend.

    Args:
        dim: Model dimension.
        dropout: Dropout rate.
        force_backend: Override backend selection.
            - None or "auto": use mamba_ssm if available, else fallback_bigru.
            - "fallback_bigru": always use BiGRU, even if mamba_ssm is available.
            - "mamba_ssm": require mamba_ssm, raise ImportError if unavailable.

    Environment variable ECHOLOCK_SEQUENCE_BACKEND can also set the backend
    (force_backend takes precedence).

    The checkpoint always records the actual backend used in self.backend.
    """

    def __init__(self, dim: int, dropout: float = 0.1, force_backend: str | None = None) -> None:
        super().__init__()
        effective = force_backend or os.environ.get("ECHOLOCK_SEQUENCE_BACKEND")

        # Explicit fallback_bigru: always use BiGRU
        if effective == "fallback_bigru":
            self.backend = "fallback_bigru"
            self.forward_mamba = None
            self.backward_mamba = None
            self.norm = None
            self.drop = None
            self.fallback = FallbackBiSequenceBlock(dim, dropout=dropout)
            return

        # Explicit mamba_ssm: fail fast if unavailable
        if effective == "mamba_ssm":
            from mamba_ssm import Mamba  # type: ignore

            self.forward_mamba = Mamba(d_model=dim)
            self.backward_mamba = Mamba(d_model=dim)
            self.norm = nn.LayerNorm(dim)
            self.drop = nn.Dropout(dropout)
            self.backend = "mamba_ssm"
            self.fallback = None
            return

        # Auto: try mamba_ssm, fall back to BiGRU
        self.backend = "fallback_bigru"
        try:
            from mamba_ssm import Mamba  # type: ignore

            self.forward_mamba = Mamba(d_model=dim)
            self.backward_mamba = Mamba(d_model=dim)
            self.norm = nn.LayerNorm(dim)
            self.drop = nn.Dropout(dropout)
            self.backend = "mamba_ssm"
            self.fallback = None
        except Exception:
            self.forward_mamba = None
            self.backward_mamba = None
            self.norm = None
            self.drop = None
            self.fallback = FallbackBiSequenceBlock(dim, dropout=dropout)

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        if self.backend != "mamba_ssm":
            return self.fallback(x, mask)
        residual = x
        y = self.norm(x)
        fwd = self.forward_mamba(y)
        bwd = torch.flip(self.backward_mamba(torch.flip(y, dims=[1])), dims=[1])
        out = residual + self.drop(0.5 * (fwd + bwd))
        if mask is not None:
            out = out * mask.unsqueeze(-1).to(out.dtype)
        return out
