from __future__ import annotations

import argparse
import os
from pathlib import Path

import pandas as pd

from echolock.data.manifest import normalize_manifest


def build_manifest(root: str | Path, out: str | Path, split: str = "train") -> Path:
    root = Path(root)
    rows = []
    for audio in list(root.rglob("*.wav")) + list(root.rglob("*.flac")):
        text = str(audio).lower()
        label = "bonafide" if any(x in text for x in ["bonafide", "real", "clean"]) else "spoof"
        replay = "replay" if "replay" in text else "unknown"
        rows.append({
            "utt_id": audio.stem,
            "path": str(audio.resolve()),
            "label": label,
            "attack": "replay" if label == "spoof" else "none",
            "domain": "replaydf",
            "language": "unknown",
            "codec": audio.suffix.lstrip("."),
            "replay": replay,
            "split": split,
            "transcript": "",
        })
    if not rows:
        raise FileNotFoundError(f"No local ReplayDF audio files found under {root}")
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    normalize_manifest(pd.DataFrame(rows)).to_csv(out, index=False)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Create EchoLock manifest for local ReplayDF data.")
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--split", default="train")
    ap.add_argument("--download", action="store_true")
    args = ap.parse_args()
    if args.download and os.environ.get("ECHOLOCK_ALLOW_BIG_DOWNLOAD") != "1":
        raise SystemExit("Large downloads are disabled. Set ECHOLOCK_ALLOW_BIG_DOWNLOAD=1 after license/storage review.")
    print(build_manifest(args.root, args.out, args.split))


if __name__ == "__main__":
    main()
