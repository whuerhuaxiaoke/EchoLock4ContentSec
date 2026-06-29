from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F


class SupConLoss(nn.Module):
    def __init__(self, temperature: float = 0.07) -> None:
        super().__init__()
        self.temperature = temperature

    def forward(self, embeddings: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        if embeddings.shape[0] < 2:
            return embeddings.new_tensor(0.0)
        z = F.normalize(embeddings, dim=-1)
        sim = z @ z.t() / self.temperature
        labels = labels.view(-1, 1)
        pos = labels.eq(labels.t()).float()
        eye = torch.eye(pos.shape[0], device=pos.device)
        pos = pos * (1.0 - eye)
        sim = sim - sim.max(dim=1, keepdim=True).values.detach()
        exp_sim = torch.exp(sim) * (1.0 - eye)
        log_prob = sim - torch.log(exp_sim.sum(dim=1, keepdim=True).clamp_min(1e-8))
        denom = pos.sum(dim=1).clamp_min(1.0)
        loss = -(pos * log_prob).sum(dim=1) / denom
        return loss.mean()


class EnhancedBonafideModelingLoss(nn.Module):
    """Bonafide compactness plus spoof separation proxy.

    This is a lightweight EBM-style objective for experiments. It contains a
    BPL-like bonafide prototype compactness term and an EOC-S-like margin term.
    """

    def __init__(self, margin: float = 1.0) -> None:
        super().__init__()
        self.margin = margin

    def forward(self, embeddings: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        bonafide = embeddings[labels < 0.5]
        spoof = embeddings[labels >= 0.5]
        if bonafide.numel() == 0:
            return embeddings.new_tensor(0.0)
        proto = bonafide.mean(dim=0, keepdim=True).detach()
        bpl = (bonafide - proto).pow(2).sum(dim=-1).mean()
        if spoof.numel() == 0:
            return bpl
        spoof_dist = torch.sqrt((spoof - proto).pow(2).sum(dim=-1).clamp_min(1e-8))
        eocs = F.relu(self.margin - spoof_dist).pow(2).mean()
        return bpl + eocs


class EchoLockLoss(nn.Module):
    def __init__(self, lambda_bce: float = 1.0, lambda_supcon: float = 0.0, lambda_ebm: float = 0.0) -> None:
        super().__init__()
        self.bce = nn.BCEWithLogitsLoss()
        self.supcon = SupConLoss()
        self.ebm = EnhancedBonafideModelingLoss()
        self.lambda_bce = lambda_bce
        self.lambda_supcon = lambda_supcon
        self.lambda_ebm = lambda_ebm

    def forward(self, outputs: dict, labels: torch.Tensor) -> tuple[torch.Tensor, dict]:
        parts = {}
        loss = outputs["logits"].new_tensor(0.0)
        if self.lambda_bce:
            parts["bce"] = self.bce(outputs["logits"], labels.float())
            loss = loss + self.lambda_bce * parts["bce"]
        if self.lambda_supcon:
            parts["supcon"] = self.supcon(outputs["embedding"], labels)
            loss = loss + self.lambda_supcon * parts["supcon"]
        if self.lambda_ebm:
            parts["ebm"] = self.ebm(outputs["embedding"], labels)
            loss = loss + self.lambda_ebm * parts["ebm"]
        parts["total"] = loss
        return loss, {k: float(v.detach().cpu()) for k, v in parts.items()}
