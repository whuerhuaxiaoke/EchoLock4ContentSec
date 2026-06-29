from __future__ import annotations

import random
from typing import Dict, List, Optional

import torch


def random_gain(wav: torch.Tensor, min_gain: float = 0.7, max_gain: float = 1.2) -> torch.Tensor:
    return wav * random.uniform(min_gain, max_gain)


def add_noise(wav: torch.Tensor, snr_db_min: float = 18.0, snr_db_max: float = 35.0) -> torch.Tensor:
    noise = torch.randn_like(wav)
    sig_power = wav.pow(2).mean().clamp_min(1e-8)
    noise_power = noise.pow(2).mean().clamp_min(1e-8)
    snr = random.uniform(snr_db_min, snr_db_max)
    scale = torch.sqrt(sig_power / (noise_power * (10.0 ** (snr / 10.0))))
    return wav + scale * noise


def add_noise_at_snr(wav: torch.Tensor, snr_db: float) -> torch.Tensor:
    """Add Gaussian noise at a specific SNR (dB). Deterministic given the current random state."""
    noise = torch.randn_like(wav)
    sig_power = wav.pow(2).mean().clamp_min(1e-8)
    noise_power = noise.pow(2).mean().clamp_min(1e-8)
    scale = torch.sqrt(sig_power / (noise_power * (10.0 ** (snr_db / 10.0))))
    return wav + scale * noise


def time_mask(wav: torch.Tensor, max_frac: float = 0.08) -> torch.Tensor:
    if wav.numel() < 32:
        return wav
    out = wav.clone()
    width = max(1, int(random.random() * max_frac * wav.numel()))
    start = random.randint(0, max(0, wav.numel() - width))
    out[start : start + width] = 0
    return out


def augment_waveform(
    wav: torch.Tensor,
    p: float = 0.5,
    noise_augment: Optional[Dict] = None,
) -> torch.Tensor:
    """Augment a waveform with optional noise augmentation.

    Args:
        wav: Input waveform tensor.
        p: Probability of applying augmentation at all.
        noise_augment: Optional dict with keys:
            - probability: float, chance of applying noise (within the p gate)
            - snr_db_choices: list of SNR values in dB to choose from
    """
    if random.random() > p:
        return wav

    out = random_gain(wav)

    if random.random() < 0.5:
        out = add_noise(out)

    if noise_augment and noise_augment.get("enabled", False):
        noise_p = noise_augment.get("probability", 0.5)
        if random.random() < noise_p:
            snr_choices = noise_augment.get("snr_db_choices", [5, 10, 20, 30])
            snr_db = random.choice(snr_choices)
            out = add_noise_at_snr(out, snr_db)

    if random.random() < 0.2:
        out = time_mask(out)

    return out.clamp(-1.0, 1.0)
