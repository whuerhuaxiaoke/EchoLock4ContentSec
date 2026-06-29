from __future__ import annotations

import argparse
import os
from pathlib import Path

import pandas as pd

from echolock.data.manifest import MANIFEST_FIELDS, normalize_manifest


def build_manifest(root: str | Path, out: str | Path, split: str = "train") -> Path:
    root = Path(root)
    rows = []
    protocols = list(root.rglob("*.txt"))
    for wav in list(root.rglob("*.wav")) + list(root.rglob("*.flac")):
        name = wav.stem
        label = "bonafide" if "bonafide" in str(wav).lower() else "spoof"
        attack = "unknown" if label == "spoof" else "none"
        rows.append({
            "utt_id": name,
            "path": str(wav.resolve()),
            "label": label,
            "attack": attack,
            "domain": "asvspoof",
            "language": "unknown",
            "codec": wav.suffix.lstrip("."),
            "replay": "unknown",
            "split": split,
            "transcript": "",
        })
    if not rows:
        raise FileNotFoundError(f"No wav/flac files found under {root}; provide a local ASVspoof root. Protocols seen: {len(protocols)}")
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    normalize_manifest(pd.DataFrame(rows))[MANIFEST_FIELDS].to_csv(out, index=False)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Create EchoLock manifest for a local ASVspoof copy.")
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--split", default="train")
    ap.add_argument("--download", action="store_true", help="Only honored with ECHOLOCK_ALLOW_BIG_DOWNLOAD=1.")
    args = ap.parse_args()
    if args.download and os.environ.get("ECHOLOCK_ALLOW_BIG_DOWNLOAD") != "1":
        raise SystemExit("Large downloads are disabled. Set ECHOLOCK_ALLOW_BIG_DOWNLOAD=1 after confirming licenses and storage.")
    print(build_manifest(args.root, args.out, args.split))


if __name__ == "__main__":
    main()
