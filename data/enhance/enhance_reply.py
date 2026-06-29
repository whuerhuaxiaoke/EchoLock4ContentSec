#!/usr/bin/env python3
"""
Replay augmentation using Room Impulse Responses (RIR).

Example

python replay_augment.py \
    --input_dir /mnt/data/zw/EchoLock4ContentSec-main/data/asvproof \
    --output_dir /mnt/data/zw/EchoLock4ContentSec-main/data/asvproof_enhanced_replay \
    --rir_dir ./rir \
    --rir_type office \
    --copy_other
"""

import argparse
import random
import shutil
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import fftconvolve
from tqdm import tqdm

SUPPORTED = {".wav", ".flac", ".mp3"}


def load_random_rir(rir_root: Path, rir_type: str):

    rir_files = list((rir_root / rir_type).glob("*.wav"))

    if len(rir_files) == 0:
        raise RuntimeError(f"No RIR found in {rir_root/rir_type}")

    rir_path = random.choice(rir_files)

    rir, sr = sf.read(rir_path)

    if rir.ndim > 1:
        rir = rir.mean(axis=1)

    rir = rir.astype(np.float32)

    rir /= np.max(np.abs(rir)) + 1e-8

    return rir


def replay(audio, rir):

    if audio.ndim > 1:

        out = np.zeros_like(audio)

        for ch in range(audio.shape[1]):

            tmp = fftconvolve(audio[:, ch], rir)

            out[:, ch] = tmp[: len(audio)]

    else:

        tmp = fftconvolve(audio, rir)

        out = tmp[: len(audio)]

    out /= np.max(np.abs(out)) + 1e-8

    return out


def process(src, dst, rir_root, rir_type):

    audio, sr = sf.read(src)

    rir = load_random_rir(rir_root, rir_type)

    out = replay(audio, rir)

    dst.parent.mkdir(parents=True, exist_ok=True)

    sf.write(dst, out, sr)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("--input_dir", required=True)

    parser.add_argument("--output_dir", required=True)

    parser.add_argument("--rir_dir", required=True)

    parser.add_argument(
        "--rir_type",
        default="office",
        help="small_room office classroom meeting_room hall",
    )

    parser.add_argument(
        "--copy_other",
        action="store_true",
    )

    args = parser.parse_args()

    input_dir = Path(args.input_dir)

    output_dir = Path(args.output_dir)

    rir_root = Path(args.rir_dir)

    files = list(input_dir.rglob("*"))

    for f in tqdm(files):

        rel = f.relative_to(input_dir)

        dst = output_dir / rel

        if f.is_dir():

            dst.mkdir(parents=True, exist_ok=True)

            continue

        if f.suffix.lower() in SUPPORTED:

            process(
                f,
                dst,
                rir_root,
                args.rir_type,
            )

        elif args.copy_other:

            dst.parent.mkdir(parents=True, exist_ok=True)

            shutil.copy2(f, dst)


if __name__ == "__main__":
    main()