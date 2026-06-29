"""Audio corruption functions for robustness benchmarking.

Pure Python implementations using numpy/scipy/torchaudio.
No ffmpeg/sox dependency required.
"""

import numpy as np
from typing import Optional


def add_noise_snr(wav: np.ndarray, sr: int, snr_db: float, seed: int = 42) -> np.ndarray:
    """Add Gaussian noise at specified SNR (dB).

    Args:
        wav: Audio waveform, shape (n_samples,) or (n_channels, n_samples).
        sr: Sample rate (unused, kept for API consistency).
        snr_db: Desired signal-to-noise ratio in dB.
        seed: Random seed for reproducibility.

    Returns:
        Noisy waveform, same shape as input.
    """
    rng = np.random.RandomState(seed)
    if wav.ndim == 1:
        signal_power = np.mean(wav ** 2)
    else:
        signal_power = np.mean(wav ** 2, axis=-1, keepdims=True)
    noise_power = signal_power / (10 ** (snr_db / 10))
    noise = rng.normal(0, np.sqrt(noise_power), size=wav.shape).astype(wav.dtype)
    return wav + noise


def random_dropout(wav: np.ndarray, sr: int, drop_prob: float = 0.01,
                   segment_ms: float = 10.0, seed: int = 42) -> np.ndarray:
    """Randomly zero-out short segments of audio.

    Args:
        wav: Audio waveform, shape (n_samples,) or (n_channels, n_samples).
        sr: Sample rate.
        drop_prob: Probability of dropping each segment.
        segment_ms: Duration of each segment in milliseconds.
        seed: Random seed for reproducibility.

    Returns:
        Audio with dropped segments, same shape as input.
    """
    rng = np.random.RandomState(seed)
    segment_samples = int(sr * segment_ms / 1000)
    out = wav.copy()
    flat = out.ravel()
    n_segments = len(flat) // segment_samples
    mask = rng.random(n_segments) < drop_prob
    for i in range(n_segments):
        if mask[i]:
            start = i * segment_samples
            flat[start:start + segment_samples] = 0.0
    return out


def clipping(wav: np.ndarray, threshold: float = 0.95) -> np.ndarray:
    """Clip audio amplitude at threshold.

    Args:
        wav: Audio waveform.
        threshold: Clipping threshold (fraction of max amplitude).

    Returns:
        Clipped waveform.
    """
    if wav.ndim == 1:
        max_amp = np.max(np.abs(wav))
    else:
        max_amp = np.max(np.abs(wav), axis=-1, keepdims=True)
    if max_amp == 0:
        return wav.copy()
    clip_val = max_amp * threshold
    return np.clip(wav, -clip_val, clip_val)


def resample_audio(wav: np.ndarray, src_sr: int, target_sr: int) -> np.ndarray:
    """Resample audio to target sample rate using linear interpolation.

    Args:
        wav: Audio waveform, shape (n_samples,) or (n_channels, n_samples).
        src_sr: Source sample rate.
        target_sr: Target sample rate.

    Returns:
        Resampled waveform.
    """
    if src_sr == target_sr:
        return wav.copy()
    import torchaudio
    import torch
    if wav.ndim == 1:
        tensor = torch.from_numpy(wav).unsqueeze(0).float()
    else:
        tensor = torch.from_numpy(wav).float()
    resampler = torchaudio.transforms.Resample(orig_freq=src_sr, new_freq=target_sr)
    resampled = resampler(tensor)
    if wav.ndim == 1:
        return resampled.squeeze(0).numpy()
    return resampled.numpy()




def resample_8k_roundtrip(wav: np.ndarray, sr: int, seed: int = 0) -> np.ndarray:
    """Round-trip resample: sr -> 8000 -> sr, preserving output length.

    Simulates bandwidth limitation of telephone networks (8 kHz)
    then resampling back to the original rate.

    Args:
        wav: Audio waveform, shape (n_samples,) or (n_channels, n_samples).
        sr: Original sample rate.
        seed: Unused, kept for API consistency.

    Returns:
        Round-trip resampled waveform, same length as input.
    """
    orig_len = wav.shape[-1]
    # Downsample to 8 kHz
    down = resample_audio(wav, sr, 8000)
    # Upsample back to original sr
    up = resample_audio(down, 8000, sr)
    # Trim or pad to original length
    if up.shape[-1] > orig_len:
        up = up[..., :orig_len]
    elif up.shape[-1] < orig_len:
        if wav.ndim == 1:
            pad = np.zeros(orig_len - up.shape[-1], dtype=up.dtype)
        else:
            pad_shape = list(up.shape)
            pad_shape[-1] = orig_len - up.shape[-1]
            pad = np.zeros(pad_shape, dtype=up.dtype)
        up = np.concatenate([up, pad], axis=-1)
    return up

# Corruption registry for easy lookup
CORRUPTIONS = {
    "clean": None,
    "resample_8k": resample_8k_roundtrip,
    "noise_snr20": lambda wav, sr, seed: add_noise_snr(wav, sr, 20.0, seed),
    "noise_snr10": lambda wav, sr, seed: add_noise_snr(wav, sr, 10.0, seed),
    "noise_snr5": lambda wav, sr, seed: add_noise_snr(wav, sr, 5.0, seed),
    "dropout_1pct": lambda wav, sr, seed: random_dropout(wav, sr, 0.01, 10.0, seed),
    "dropout_3pct": lambda wav, sr, seed: random_dropout(wav, sr, 0.03, 10.0, seed),
    "clipping_mild": lambda wav, sr, seed: clipping(wav, 0.95),
}
