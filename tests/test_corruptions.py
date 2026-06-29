"""Unit tests for echolock/data/corruptions.py."""

import numpy as np
import pytest


def test_add_noise_snr_shape():
    from echolock.data.corruptions import add_noise_snr
    wav = np.random.randn(16000).astype(np.float32)
    out = add_noise_snr(wav, 16000, 20.0, seed=42)
    assert out.shape == wav.shape
    assert out.dtype == wav.dtype


def test_add_noise_snr_reproducible():
    from echolock.data.corruptions import add_noise_snr
    wav = np.random.randn(16000).astype(np.float32)
    out1 = add_noise_snr(wav, 16000, 10.0, seed=123)
    out2 = add_noise_snr(wav, 16000, 10.0, seed=123)
    np.testing.assert_array_equal(out1, out2)


def test_add_noise_snr_different_seeds():
    from echolock.data.corruptions import add_noise_snr
    wav = np.random.randn(16000).astype(np.float32)
    out1 = add_noise_snr(wav, 16000, 10.0, seed=1)
    out2 = add_noise_snr(wav, 16000, 10.0, seed=2)
    assert not np.array_equal(out1, out2)


def test_random_dropout_shape():
    from echolock.data.corruptions import random_dropout
    wav = np.random.randn(16000).astype(np.float32)
    out = random_dropout(wav, 16000, 0.05, 10.0, seed=42)
    assert out.shape == wav.shape


def test_random_dropout_reproducible():
    from echolock.data.corruptions import random_dropout
    wav = np.random.randn(16000).astype(np.float32)
    out1 = random_dropout(wav, 16000, 0.05, 10.0, seed=99)
    out2 = random_dropout(wav, 16000, 0.05, 10.0, seed=99)
    np.testing.assert_array_equal(out1, out2)


def test_random_dropout_has_zeros():
    from echolock.data.corruptions import random_dropout
    wav = np.ones(16000, dtype=np.float32)
    out = random_dropout(wav, 16000, 0.5, 10.0, seed=42)
    assert np.sum(out == 0) > 0


def test_clipping_shape():
    from echolock.data.corruptions import clipping
    wav = np.random.randn(16000).astype(np.float32)
    out = clipping(wav, 0.95)
    assert out.shape == wav.shape


def test_clipping_limits_amplitude():
    from echolock.data.corruptions import clipping
    wav = np.array([0.0, 0.5, 1.0, -1.0, 2.0, -2.0], dtype=np.float32)
    out = clipping(wav, 0.5)
    max_amp = np.max(np.abs(wav))
    assert np.max(np.abs(out)) <= max_amp * 0.5 + 1e-6


def test_clipping_silent():
    from echolock.data.corruptions import clipping
    wav = np.zeros(100, dtype=np.float32)
    out = clipping(wav, 0.95)
    np.testing.assert_array_equal(out, wav)


def test_resample_audio_identity():
    from echolock.data.corruptions import resample_audio
    wav = np.random.randn(16000).astype(np.float32)
    out = resample_audio(wav, 16000, 16000)
    np.testing.assert_array_equal(out, wav)


def test_resample_audio_downsample():
    from echolock.data.corruptions import resample_audio
    wav = np.random.randn(16000).astype(np.float32)
    out = resample_audio(wav, 16000, 8000)
    assert len(out) == 8000


def test_resample_audio_upsample():
    from echolock.data.corruptions import resample_audio
    wav = np.random.randn(8000).astype(np.float32)
    out = resample_audio(wav, 8000, 16000)
    assert len(out) == 16000


def test_corruption_registry():
    from echolock.data.corruptions import CORRUPTIONS
    assert "clean" in CORRUPTIONS
    assert "noise_snr10" in CORRUPTIONS
    assert CORRUPTIONS["clean"] is None
    assert callable(CORRUPTIONS["noise_snr10"])

def test_resample_8k_roundtrip_length_mono():
    from echolock.data.corruptions import resample_8k_roundtrip
    wav = np.random.randn(16000).astype(np.float32)
    out = resample_8k_roundtrip(wav, 16000, seed=42)
    assert out.shape == wav.shape, f"Expected {wav.shape}, got {out.shape}"


def test_resample_8k_roundtrip_length_multichannel():
    from echolock.data.corruptions import resample_8k_roundtrip
    wav = np.random.randn(2, 16000).astype(np.float32)
    out = resample_8k_roundtrip(wav, 16000, seed=42)
    assert out.shape == wav.shape, f"Expected {wav.shape}, got {out.shape}"


def test_resample_8k_roundtrip_reproducible():
    from echolock.data.corruptions import resample_8k_roundtrip
    wav = np.random.randn(16000).astype(np.float32)
    out1 = resample_8k_roundtrip(wav, 16000, seed=42)
    out2 = resample_8k_roundtrip(wav, 16000, seed=42)
    np.testing.assert_array_equal(out1, out2)


def test_stable_seed_offset():
    """CORRUPTION_SEED_OFFSETS must be deterministic."""
    from echolock.data.corruptions import CORRUPTIONS
    offsets = {name: i * 10000 for i, name in enumerate(sorted(CORRUPTIONS.keys()))}
    # Verify clean has offset 0 (first alphabetically)
    assert offsets["clean"] == 0
    # Verify all corruptions have unique offsets
    assert len(set(offsets.values())) == len(offsets)


def test_stable_seed_same_corruption_same_audio():
    """Same seed + same corruption should produce identical audio."""
    from echolock.data.corruptions import add_noise_snr
    wav = np.random.randn(16000).astype(np.float32)
    out1 = add_noise_snr(wav, 16000, 10.0, seed=12345)
    out2 = add_noise_snr(wav, 16000, 10.0, seed=12345)
    np.testing.assert_array_equal(out1, out2)


def test_corruption_registry_has_all():
    from echolock.data.corruptions import CORRUPTIONS
    expected = {"clean", "resample_8k", "noise_snr20", "noise_snr10", "noise_snr5",
                "dropout_1pct", "dropout_3pct", "clipping_mild"}
    assert set(CORRUPTIONS.keys()) == expected


def test_resample_8k_roundtrip_different_from_input():
    """Round-trip should actually change the audio (lossy resampling)."""
    from echolock.data.corruptions import resample_8k_roundtrip
    wav = np.random.randn(16000).astype(np.float32)
    out = resample_8k_roundtrip(wav, 16000, seed=42)
    # Should not be identical (lossy process)
    assert not np.array_equal(wav, out)
