#!/usr/bin/env python3
"""
Add Gaussian noise to every audio file in ASVProof.

Example:
python noise_augment.py \
    --input_dir /mnt/data/zw/EchoLock4ContentSec-main/data/asvproof \
    --output_dir /mnt/data/zw/EchoLock4ContentSec-main/data/asvproof_enhanced_noise \
    --snr 15 \
    --copy_other

Supported:
    wav
    flac
    mp3
"""

import argparse
import shutil
from pathlib import Path

import numpy as np
import soundfile as sf
from tqdm import tqdm

SUPPORTED = {".wav", ".flac", ".mp3"}


def add_noise(audio, snr_db):
    """
    Add white Gaussian noise according to target SNR.
    """

    signal_power = np.mean(audio ** 2)

    noise_power = signal_power / (10 ** (snr_db / 10))

    noise = np.random.normal(
        0,
        np.sqrt(noise_power),
        audio.shape,
    )

    enhanced = audio + noise

    enhanced = np.clip(enhanced, -1.0, 1.0)

    return enhanced


def process_audio(src, dst, snr):

    dst.parent.mkdir(parents=True, exist_ok=True)

    audio, sr = sf.read(src)

    enhanced = add_noise(audio, snr)

    sf.write(
        dst,
        enhanced,
        sr,
    )


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--input_dir",
        required=True,
    )

    parser.add_argument(
        "--output_dir",
        required=True,
    )

    parser.add_argument(
        "--snr",
        type=float,
        default=15,
        help="Target SNR in dB. Example: 30 20 15 10 5",
    )

    parser.add_argument(
        "--copy_other",
        action="store_true",
    )

    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)

    files = list(input_dir.rglob("*"))

    for f in tqdm(files):

        rel = f.relative_to(input_dir)
        dst = output_dir / rel

        if f.is_dir():
            dst.mkdir(parents=True, exist_ok=True)
            continue

        if f.suffix.lower() in SUPPORTED:

            process_audio(
                f,
                dst,
                args.snr,
            )

        elif args.copy_other:

            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(f, dst)


if __name__ == "__main__":
    main()