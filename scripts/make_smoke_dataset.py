from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import wavfile
from scipy.signal import chirp, lfilter

MANIFEST_FIELDS = ["utt_id", "path", "label", "attack", "domain", "language", "codec", "replay", "split", "transcript"]


def normalize(x: np.ndarray) -> np.ndarray:
    x = np.nan_to_num(x.astype(np.float32))
    peak = np.max(np.abs(x)) + 1e-8
    return 0.85 * x / peak


def speech_like(rng: np.random.Generator, sr: int, seconds: float) -> np.ndarray:
    n = int(sr * seconds)
    t = np.arange(n) / sr
    f0 = rng.uniform(90, 220) + 15 * np.sin(2 * np.pi * rng.uniform(1.5, 4.0) * t)
    phase = np.cumsum(2 * np.pi * f0 / sr)
    sig = np.zeros(n, dtype=np.float32)
    for k in range(1, 6):
        sig += (1.0 / k) * np.sin(k * phase + rng.uniform(0, 2 * np.pi))
    env = 0.55 + 0.45 * np.sin(2 * np.pi * rng.uniform(2, 5) * t + rng.uniform(0, 2 * np.pi))
    gate = (np.sin(2 * np.pi * rng.uniform(3, 7) * t) > -0.65).astype(np.float32)
    breath = 0.015 * rng.normal(size=n)
    formant = lfilter([1.0], [1.0, -0.82 + 0.1 * rng.random()], sig)
    return normalize((formant * env * gate) + breath)


def spoof_transform(x: np.ndarray, rng: np.random.Generator, sr: int, attack: str) -> np.ndarray:
    y = x.copy()
    if attack == "phase_anomaly":
        spec = np.fft.rfft(y)
        phase_noise = np.exp(1j * rng.normal(0, 0.7, size=spec.shape))
        y = np.fft.irfft(np.abs(spec) * phase_noise, n=len(y)).astype(np.float32)
    elif attack == "oversmooth":
        y = lfilter(np.ones(9) / 9.0, [1.0], y).astype(np.float32)
    elif attack == "hf_attenuation":
        spec = np.fft.rfft(y)
        freqs = np.fft.rfftfreq(len(y), 1.0 / sr)
        spec *= np.where(freqs > 3600, 0.12, 1.0)
        y = np.fft.irfft(spec, n=len(y)).astype(np.float32)
    elif attack == "modulation":
        t = np.arange(len(y)) / sr
        y = y * (0.7 + 0.3 * np.sin(2 * np.pi * rng.uniform(18, 42) * t))
    elif attack == "codec_like":
        levels = rng.choice([32, 64, 128])
        y = np.round(y * levels) / levels
        y += 0.01 * rng.normal(size=len(y))
    elif attack == "replay_noisy":
        delay = int(rng.uniform(0.012, 0.035) * sr)
        echo = np.pad(y[:-delay], (delay, 0)) if delay > 0 else y
        y = 0.75 * y + 0.25 * echo + 0.025 * rng.normal(size=len(y))
    return normalize(y)


def write_wav(path: Path, sr: int, x: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    wavfile.write(path, sr, (normalize(x) * 32767).astype(np.int16))


def make_dataset(out: Path, n: int, sr: int = 16000, seconds: float = 1.4, seed: int = 1337) -> None:
    rng = np.random.default_rng(seed)
    rows = []
    attacks = ["phase_anomaly", "oversmooth", "hf_attenuation", "modulation", "codec_like", "replay_noisy"]
    for i in range(n):
        split = "train" if i < int(0.7 * n) else "dev" if i < int(0.85 * n) else "eval"
        label = "bonafide" if i % 2 == 0 else "spoof"
        base = speech_like(rng, sr, seconds + rng.uniform(-0.15, 0.25))
        attack = "none"
        replay = "none"
        codec = "wav"
        if label == "spoof":
            attack = attacks[(i // 2) % len(attacks)]
            base = spoof_transform(base, rng, sr, attack)
            replay = "replay" if attack == "replay_noisy" else "none"
            codec = "codec_proxy" if attack == "codec_like" else "wav"
        utt = f"sample_{i:04d}"
        rel = Path("wav") / f"{utt}.wav"
        write_wav(out / rel, sr, base)
        rows.append({
            "utt_id": utt,
            "path": str(out / rel),
            "label": label,
            "attack": attack,
            "domain": "synthetic_smoke",
            "language": "synthetic",
            "codec": codec,
            "replay": replay,
            "split": split,
            "transcript": "",
        })
    df = pd.DataFrame(rows, columns=MANIFEST_FIELDS)
    out.mkdir(parents=True, exist_ok=True)
    for split, g in df.groupby("split"):
        g.to_csv(out / f"{split}.csv", index=False)
    df.to_csv(out / "all.csv", index=False)
    print(f"wrote {len(df)} files under {out}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate tiny synthetic EchoLock smoke dataset.")
    ap.add_argument("--out", default="data/smoke")
    ap.add_argument("--n", type=int, default=128)
    ap.add_argument("--sample-rate", type=int, default=16000)
    ap.add_argument("--seconds", type=float, default=1.4)
    ap.add_argument("--seed", type=int, default=1337)
    args = ap.parse_args()
    make_dataset(Path(args.out), args.n, args.sample_rate, args.seconds, args.seed)


if __name__ == "__main__":
    main()
