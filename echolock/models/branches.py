from __future__ import annotations

import torch
from torch import nn

from .bimamba import BiMambaBlock


class TemporalBranch(nn.Module):
    def __init__(self, dim: int, layers: int = 2, dropout: float = 0.1, sequence_backend: str | None = None) -> None:
        super().__init__()
        self.blocks = nn.ModuleList([BiMambaBlock(dim, dropout=dropout, force_backend=sequence_backend) for _ in range(layers)])
        self.norm = nn.LayerNorm(dim)

    @property
    def backend(self) -> str:
        return self.blocks[0].backend if self.blocks else "none"

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        for block in self.blocks:
            x = block(x, mask)
        return self.norm(x)


class CodebookBranch(nn.Module):
    def __init__(self, dim: int, num_codebooks: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.num_codebooks = num_codebooks
        self.conv = nn.Sequential(
            nn.Conv1d(dim, dim, kernel_size=3, padding=1, groups=max(1, dim // 16)),
            nn.GELU(),
            nn.Conv1d(dim, dim, kernel_size=1),
            nn.Dropout(dropout),
        )
        self.norm = nn.LayerNorm(dim)

    def forward(self, per_codebook: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        # per_codebook: [B, Q, T, D]
        x = per_codebook.mean(dim=1)
        y = self.conv(x.transpose(1, 2)).transpose(1, 2)
        if mask is not None:
            y = y * mask.unsqueeze(-1).to(y.dtype)
        return self.norm(x + y)


class GatedFusion(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.gate = nn.Sequential(nn.Linear(dim * 2, dim), nn.Sigmoid())
        self.out = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim), nn.GELU())

    def forward(self, temporal: torch.Tensor, spectral: torch.Tensor) -> torch.Tensor:
        g = self.gate(torch.cat([temporal, spectral], dim=-1))
        return self.out(g * temporal + (1.0 - g) * spectral)
