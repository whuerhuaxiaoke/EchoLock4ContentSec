"""Tests for noise augmentation in echolock/data/augment.py."""

import random

import pytest
import torch


def test_noise_augment_preserves_shape():
    """Noise augmentation should not change waveform shape."""
    from echolock.data.augment import augment_waveform

    wav = torch.randn(32000)
    random.seed(42)
    torch.manual_seed(42)
    out = augment_waveform(wav, p=1.0, noise_augment={
        "enabled": True,
        "probability": 1.0,
        "snr_db_choices": [10],
    })
    assert out.shape == wav.shape


def test_noise_augment_reproducible_with_seed():
    """Same seed should produce identical output."""
    from echolock.data.augment import augment_waveform

    wav = torch.randn(32000)
    noise_cfg = {"enabled": True, "probability": 1.0, "snr_db_choices": [10]}

    random.seed(123)
    torch.manual_seed(123)
    out1 = augment_waveform(wav.clone(), p=1.0, noise_augment=noise_cfg)

    random.seed(123)
    torch.manual_seed(123)
    out2 = augment_waveform(wav.clone(), p=1.0, noise_augment=noise_cfg)

    torch.testing.assert_close(out1, out2)


def test_noise_augment_snr_approximate():
    """Added noise should produce roughly the target SNR."""
    from echolock.data.augment import add_noise_at_snr

    torch.manual_seed(42)
    wav = torch.randn(160000)  # 10s at 16kHz
    target_snr_db = 10.0
    noisy = add_noise_at_snr(wav, target_snr_db)

    sig_power = wav.pow(2).mean()
    noise = noisy - wav
    noise_power = noise.pow(2).mean()
    actual_snr = 10.0 * torch.log10(sig_power / noise_power.clamp_min(1e-10))

    assert abs(actual_snr.item() - target_snr_db) < 1.0, (
        f"Expected SNR ~{target_snr_db}, got {actual_snr.item():.2f}"
    )


def test_noise_augment_disabled_no_noise():
    """When noise_augment is None or disabled, no noise-specific augmentation applied."""
    from echolock.data.augment import augment_waveform

    wav = torch.randn(32000)
    # With noise_augment=None, should still work (original behavior)
    random.seed(42)
    torch.manual_seed(42)
    out = augment_waveform(wav.clone(), p=1.0, noise_augment=None)
    assert out.shape == wav.shape

    # With noise_augment disabled
    random.seed(42)
    torch.manual_seed(42)
    out2 = augment_waveform(wav.clone(), p=1.0, noise_augment={"enabled": False})
    assert out2.shape == wav.shape


def test_augment_false_no_change():
    """When p=0 (augment=False gate), waveform is unchanged."""
    from echolock.data.augment import augment_waveform

    wav = torch.randn(32000)
    out = augment_waveform(wav.clone(), p=0.0, noise_augment={
        "enabled": True, "probability": 1.0, "snr_db_choices": [5],
    })
    torch.testing.assert_close(out, wav)
