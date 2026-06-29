#!/usr/bin/env python3
"""
Codec augmentation for ASVProof dataset.

Example:
python codec_augment.py \
    --input_dir /mnt/data/zw/EchoLock4ContentSec-main/data/asvproof \
    --output_dir /mnt/data/zw/EchoLock4ContentSec-main/data/asvproof_enhanced_codec \
    --bitrate 64k

Requirements:
    ffmpeg
"""

import argparse
import os
import shutil
import subprocess
from pathlib import Path
from tqdm import tqdm

SUPPORTED = {".wav", ".flac", ".mp3"}


def codec_compress(src: Path, dst: Path, bitrate: str):
    """
    Re-encode audio using MP3 and decode back to original extension.
    """

    dst.parent.mkdir(parents=True, exist_ok=True)

    tmp_mp3 = dst.with_suffix(".tmp.mp3")

    # encode
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-i",
            str(src),
            "-codec:a",
            "libmp3lame",
            "-b:a",
            bitrate,
            str(tmp_mp3),
        ],
        check=True,
    )

    # decode back
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-i",
            str(tmp_mp3),
            str(dst),
        ],
        check=True,
    )

    tmp_mp3.unlink()


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--input_dir",
        type=str,
        required=True,
    )

    parser.add_argument(
        "--output_dir",
        type=str,
        required=True,
    )

    parser.add_argument(
        "--bitrate",
        type=str,
        default="64k",
        help="32k 48k 64k 96k 128k ...",
    )

    parser.add_argument(
        "--copy_other",
        action="store_true",
        help="Copy non-audio files.",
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

            codec_compress(
                f,
                dst,
                args.bitrate,
            )

        elif args.copy_other:

            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(f, dst)


if __name__ == "__main__":
    main()