from __future__ import annotations

import torch
from torch import nn

from .branches import CodebookBranch, GatedFusion, TemporalBranch
from .pooling import AttentionPooling


class EchoLockDetector(nn.Module):
    def __init__(
        self,
        num_codebooks: int = 4,
        vocab_size: int = 128,
        embed_dim: int = 48,
        hidden_dim: int = 96,
        num_layers: int = 2,
        dropout: float = 0.1,
        packing: str = "shuffle_aware",
        sequence_backend: str | None = None,
    ) -> None:
        super().__init__()
        self.num_codebooks = num_codebooks
        self.vocab_size = vocab_size
        self.embed_dim = embed_dim
        self.hidden_dim = hidden_dim
        self.packing = packing
        self.embeddings = nn.ModuleList([nn.Embedding(vocab_size, embed_dim) for _ in range(num_codebooks)])
        self.codebook_bias = nn.Parameter(torch.zeros(num_codebooks, embed_dim))
        self.bottleneck = nn.Sequential(
            nn.Linear(embed_dim * num_codebooks, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.per_codebook_proj = nn.Linear(embed_dim, hidden_dim)
        self.temporal = TemporalBranch(hidden_dim, layers=num_layers, dropout=dropout, sequence_backend=sequence_backend)
        self.spectral = CodebookBranch(hidden_dim, num_codebooks=num_codebooks, dropout=dropout)
        self.cross_attn = nn.MultiheadAttention(hidden_dim, num_heads=4, dropout=dropout, batch_first=True)
        self.fusion = GatedFusion(hidden_dim)
        self.pool = AttentionPooling(hidden_dim)
        self.head = nn.Sequential(nn.LayerNorm(hidden_dim), nn.Linear(hidden_dim, hidden_dim // 2), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden_dim // 2, 1))

    def _embed_tokens(self, tokens: torch.Tensor) -> torch.Tensor:
        embs = []
        for q, emb in enumerate(self.embeddings):
            tok = tokens[:, q, :].clamp(0, self.vocab_size - 1)
            embs.append(emb(tok) + self.codebook_bias[q].view(1, 1, -1))
        return torch.stack(embs, dim=1)  # [B, Q, T, E]

    def forward(self, tokens: torch.Tensor, mask: torch.Tensor | None = None):
        if tokens.ndim != 3:
            raise ValueError(f"Expected tokens [B,Q,T], got {tuple(tokens.shape)}")
        b, q, t = tokens.shape
        if q != self.num_codebooks:
            raise ValueError(f"Expected {self.num_codebooks} codebooks, got {q}")
        if mask is None:
            mask = torch.ones(b, t, dtype=torch.bool, device=tokens.device)
        xq = self._embed_tokens(tokens.long())
        packed = xq.permute(0, 2, 1, 3).reshape(b, t, q * self.embed_dim)
        x = self.bottleneck(packed)
        per_codebook = self.per_codebook_proj(xq)
        temporal = self.temporal(x, mask)
        spectral = self.spectral(per_codebook, mask)
        attended, attn_weights = self.cross_attn(temporal, spectral, spectral, key_padding_mask=~mask.bool(), need_weights=True)
        fused = self.fusion(attended, spectral)
        embedding, attn = self.pool(fused, mask)
        logits = self.head(embedding).squeeze(-1)
        return {
            "logits": logits,
            "prob_spoof": torch.sigmoid(logits),
            "embedding": embedding,
            "attn": attn,
            "debug": {
                "sequence_backend": self.temporal.backend,
                "packing": self.packing,
                "cross_attention_shape": tuple(attn_weights.shape) if attn_weights is not None else None,
            },
        }
