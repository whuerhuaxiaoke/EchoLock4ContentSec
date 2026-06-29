#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow.parquet as pq

from echolock.data.manifest import normalize_manifest

SPLITS = {
    "train": "train-00000-of-00001.parquet",
    "dev": "validation-00000-of-00001.parquet",
    "eval": "test-00000-of-00001.parquet",
}


def label_from_value(value: Any) -> str:
    text = str(value).lower()
    if text in {"bonafide", "bona-fide", "genuine", "real", "0"}:
        return "bonafide"
    if text in {"spoof", "fake", "1"}:
        return "spoof"
    raise ValueError(f"Unsupported ASVspoof label: {value!r}")


def suffix_for(audio_name: str, audio_bytes: bytes | None) -> str:
    suffix = Path(audio_name).suffix.lower()
    if suffix in {".wav", ".flac", ".mp3", ".ogg"}:
        return suffix
    if audio_bytes:
        if audio_bytes.startswith(b"fLaC"):
            return ".flac"
        if audio_bytes.startswith(b"RIFF"):
            return ".wav"
        if audio_bytes.startswith(b"ID3") or audio_bytes[:2] in {b"\xff\xfb", b"\xff\xf3", b"\xff\xf2"}:
            return ".mp3"
    return ".flac"


def extract_audio_bytes(audio: Any) -> bytes:
    if isinstance(audio, dict):
        data = audio.get("bytes")
        if data is None:
            raise ValueError("Audio dict has no 'bytes' field")
        return bytes(data)
    if isinstance(audio, (bytes, bytearray, memoryview)):
        return bytes(audio)
    raise TypeError(f"Unsupported audio field type: {type(audio)!r}")


def safe_id(value: Any, fallback: str) -> str:
    text = str(value or fallback)
    text = Path(text).name
    return "".join(ch if ch.isalnum() or ch in {"-", "_", "."} else "_" for ch in text).strip("._") or fallback


def export_split(parquet_path: Path, split: str, out_root: Path, per_label: int, batch_size: int) -> dict:
    pf = pq.ParquetFile(parquet_path)
    columns = set(pf.schema_arrow.names)
    required = {"audio", "key"}
    missing = sorted(required - columns)
    if missing:
        raise ValueError(f"{parquet_path} missing required columns: {missing}; columns={sorted(columns)}")
    read_cols = [c for c in ["speaker_id", "audio_file_name", "audio", "system_id", "key"] if c in columns]
    counts = {"bonafide": 0, "spoof": 0}
    rows: list[dict[str, Any]] = []
    audio_dir = out_root / "audio" / split
    audio_dir.mkdir(parents=True, exist_ok=True)
    scanned = 0
    for batch in pf.iter_batches(batch_size=batch_size, columns=read_cols):
        data = batch.to_pylist()
        for item in data:
            scanned += 1
            label = label_from_value(item.get("key"))
            if counts[label] >= per_label:
                continue
            audio_name = str(item.get("audio_file_name") or item.get("speaker_id") or f"{split}_{scanned:08d}")
            utt = safe_id(audio_name, f"{split}_{scanned:08d}")
            audio_bytes = extract_audio_bytes(item.get("audio"))
            suffix = suffix_for(audio_name, audio_bytes)
            dest = audio_dir / f"{utt}{suffix}"
            if dest.exists():
                dest = audio_dir / f"{utt}_{scanned:08d}{suffix}"
                utt = dest.stem
            dest.write_bytes(audio_bytes)
            attack = str(item.get("system_id") or "none")
            if label == "bonafide" or attack in {"-", "None", "none", "nan"}:
                attack = "none"
            rows.append({
                "utt_id": utt,
                "path": str(dest.resolve()),
                "label": label,
                "attack": attack,
                "domain": "asvspoof2019_la_hf",
                "language": "en",
                "codec": suffix.lstrip("."),
                "replay": "logical_access",
                "split": split,
                "transcript": "",
            })
            counts[label] += 1
            if all(value >= per_label for value in counts.values()):
                break
        if all(value >= per_label for value in counts.values()):
            break
    if not rows:
        raise RuntimeError(f"No rows exported from {parquet_path}")
    if not all(value >= per_label for value in counts.values()):
        raise RuntimeError(f"Could not collect {per_label} per label from {parquet_path}; counts={counts}, scanned={scanned}")
    manifest = out_root / f"{split}.csv"
    normalize_manifest(pd.DataFrame(rows)).to_csv(manifest, index=False)
    return {"split": split, "manifest": str(manifest), "rows": len(rows), "counts": counts, "scanned": scanned, "audio_dir": str(audio_dir)}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Export balanced ASVspoof2019 LA HF parquet subsets into EchoLock manifests.")
    ap.add_argument("--parquet-dir", default="/mnt/data/zw/EchoLock4ContentSec-main/data/asvproof/data")
    ap.add_argument("--out-root", default="data/asvspoof_hf/real_protocol_subset")
    ap.add_argument("--train-per-label", type=int, default=160)
    ap.add_argument("--dev-per-label", type=int, default=60)
    ap.add_argument("--eval-per-label", type=int, default=80)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--splits", nargs="+", choices=sorted(SPLITS), default=list(SPLITS), help="Subset splits to export: train dev eval")
    args = ap.parse_args(argv)
    parquet_dir = Path(args.parquet_dir)
    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    targets = {"train": args.train_per_label, "dev": args.dev_per_label, "eval": args.eval_per_label}
    report = []
    for split in args.splits:
        filename = SPLITS[split]
        path = parquet_dir / filename
        if not path.exists():
            raise FileNotFoundError(path)
        report.append(export_split(path, split, out_root, targets[split], args.batch_size))
    existing = [out_root / f"{split}.csv" for split in SPLITS if (out_root / f"{split}.csv").exists()]
    if existing:
        all_df = pd.concat([pd.read_csv(path) for path in existing], ignore_index=True)
        normalize_manifest(all_df).to_csv(out_root / "all.csv", index=False)
    report_path = out_root / "export_report.json"
    prior = []
    if report_path.exists():
        try:
            prior = json.loads(report_path.read_text(encoding="utf-8"))
        except Exception:
            prior = []
    by_split = {item.get("split"): item for item in prior if isinstance(item, dict)}
    by_split.update({item.get("split"): item for item in report})
    (out_root / "export_report.json").write_text(json.dumps([by_split[k] for k in SPLITS if k in by_split], indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
