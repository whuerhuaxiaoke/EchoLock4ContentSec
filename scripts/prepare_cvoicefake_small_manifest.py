#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path
from typing import Iterable

import pandas as pd

from echolock.data.manifest import normalize_manifest

AUDIO_EXTS = {".wav", ".flac", ".mp3", ".ogg", ".m4a"}
BONAFIDE_HINTS = {"bonafide", "bona-fide", "real", "human", "genuine", "original", "source"}
SPOOF_HINTS = {"spoof", "fake", "generated", "synth", "clone", "parallel", "melgan", "griffin", "world", "diffwave", "pwg"}
LANG_MAP = {
    "en": "en", "eng": "en", "english": "en",
    "zh": "zh", "cn": "zh", "chinese": "zh", "mandarin": "zh",
    "de": "de", "ger": "de", "german": "de",
    "fr": "fr", "fre": "fr", "french": "fr",
    "it": "it", "ita": "it", "italian": "it",
}
ATTACK_HINTS = {
    "parallel_wavegan": ["parallel_wavegan", "parallel-wavegan", "pwg"],
    "multiband_melgan": ["multi_band_melgan", "multi-band-melgan", "multiband", "mbmelgan"],
    "style_melgan": ["style_melgan", "style-melgan", "stylemelgan"],
    "griffin_lim": ["griffin_lim", "griffin-lim", "griffinlim"],
    "world": ["world"],
    "diffwave": ["diffwave", "diff_wave"],
}


def norm_parts(path: Path) -> list[str]:
    parts = []
    for part in path.parts:
        clean = "".join(ch.lower() if ch.isalnum() else "_" for ch in part).strip("_")
        if clean:
            parts.append(clean)
    return parts


def infer_label(path: Path) -> str:
    parts = [part for part in norm_parts(path) if not part.startswith("cvoicefake")]
    if any(part in BONAFIDE_HINTS or part == "bona_fide" for part in parts):
        return "bonafide"
    text = "_".join(parts)
    if any(h in text for h in SPOOF_HINTS):
        return "spoof"
    return "bonafide" if "real" in parts else "spoof"


def infer_language(path: Path) -> str:
    for part in norm_parts(path):
        if part in LANG_MAP:
            return LANG_MAP[part]
    text = "_".join(norm_parts(path))
    for key, value in LANG_MAP.items():
        if f"_{key}_" in f"_{text}_":
            return value
    return "unknown"


def infer_attack(path: Path, label: str) -> str:
    if label == "bonafide":
        return "none"
    text = "_".join(norm_parts(path))
    for attack, hints in ATTACK_HINTS.items():
        if any(h.replace("-", "_") in text for h in hints):
            return attack
    return "unknown"


def stable_utt(path: Path, root: Path) -> str:
    rel = path.relative_to(root).as_posix()
    stem = path.stem
    digest = hashlib.sha1(rel.encode("utf-8")).hexdigest()[:10]
    safe = "".join(ch if ch.isalnum() or ch in {"-", "_"} else "_" for ch in stem).strip("_") or "audio"
    return f"{safe}_{digest}"


def scan_audio(root: Path) -> list[dict]:
    rows = []
    for audio in sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in AUDIO_EXTS):
        label = infer_label(audio)
        rows.append({
            "utt_id": stable_utt(audio, root),
            "path": str(audio.resolve()),
            "label": label,
            "attack": infer_attack(audio, label),
            "domain": "cvoicefake_small",
            "language": infer_language(audio),
            "codec": audio.suffix.lower().lstrip("."),
            "replay": "none",
            "split": "unknown",
            "transcript": "",
        })
    if not rows:
        raise FileNotFoundError(f"No audio files found under {root}")
    return rows


def split_rows(rows: list[dict], seed: int, train_ratio: float, dev_ratio: float) -> dict[str, list[dict]]:
    rng = random.Random(seed)
    by_label: dict[str, list[dict]] = {"bonafide": [], "spoof": []}
    for row in rows:
        by_label.setdefault(row["label"], []).append(row)
    splits = {"train": [], "dev": [], "eval": []}
    for label_rows in by_label.values():
        rng.shuffle(label_rows)
        n = len(label_rows)
        n_train = int(round(n * train_ratio))
        n_dev = int(round(n * dev_ratio))
        for split, chunk in [
            ("train", label_rows[:n_train]),
            ("dev", label_rows[n_train:n_train + n_dev]),
            ("eval", label_rows[n_train + n_dev:]),
        ]:
            for row in chunk:
                item = dict(row)
                item["split"] = split
                splits[split].append(item)
    for split_rows_ in splits.values():
        rng.shuffle(split_rows_)
    return splits


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Prepare EchoLock manifests from extracted CVoiceFake small audio.")
    ap.add_argument("--root", default="data/CVoiceFake_small")
    ap.add_argument("--out-root", default="data/CVoiceFake_small/manifests")
    ap.add_argument("--seed", type=int, default=20260609)
    ap.add_argument("--train-ratio", type=float, default=0.8)
    ap.add_argument("--dev-ratio", type=float, default=0.1)
    args = ap.parse_args(argv)
    root = Path(args.root)
    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    rows = scan_audio(root)
    splits = split_rows(rows, seed=args.seed, train_ratio=args.train_ratio, dev_ratio=args.dev_ratio)
    report = {"root": str(root), "total": len(rows), "splits": {}, "labels": pd.Series([r["label"] for r in rows]).value_counts().to_dict()}
    frames = []
    for split, split_rows_ in splits.items():
        df = normalize_manifest(pd.DataFrame(split_rows_))
        df.to_csv(out_root / f"{split}.csv", index=False)
        frames.append(df)
        report["splits"][split] = {"rows": len(df), "labels": df["label"].value_counts().to_dict(), "manifest": str(out_root / f"{split}.csv")}
    all_df = normalize_manifest(pd.concat(frames, ignore_index=True))
    all_df.to_csv(out_root / "all.csv", index=False)
    (out_root / "prepare_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
