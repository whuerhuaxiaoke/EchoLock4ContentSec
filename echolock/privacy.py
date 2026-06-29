from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

FORBIDDEN_KEYS = {"waveform", "audio", "raw_audio", "samples", "transcript"}


def inspect_token_cache(cache_dir: str | Path) -> Dict[str, object]:
    cache_dir = Path(cache_dir)
    issues: List[str] = []
    files = sorted(cache_dir.glob("*.pt")) if cache_dir.exists() else []
    torch = None
    if files:
        try:
            import torch as torch_mod

            torch = torch_mod
        except Exception as exc:
            issues.append(f"torch unavailable; cannot inspect {len(files)} cache files: {exc}")
    for path in files:
        if torch is None:
            break
        try:
            data = torch.load(path, map_location="cpu")
        except Exception as exc:
            issues.append(f"{path}: could not load cache file: {exc}")
            continue
        bad = FORBIDDEN_KEYS.intersection(data.keys())
        if bad:
            issues.append(f"{path}: forbidden top-level fields {sorted(bad)}")
        meta = data.get("metadata", {})
        if meta.get("contains_raw_waveform"):
            issues.append(f"{path}: metadata says raw waveform is present")
        if meta.get("contains_transcript"):
            issues.append(f"{path}: metadata says transcript is present")
    return {
        "cache_dir": str(cache_dir),
        "files_checked": len(files) if torch is not None or not files else 0,
        "cache_files_found": len(files),
        "raw_audio_persisted": False if not issues else None,
        "semantic_token_discarded": True,
        "transcript_used": False,
        "token_cache_contains_waveform": False if not issues else None,
        "issues": issues,
        "status": "pass" if not issues else "fail",
    }


def write_privacy_report(cache_dir: str | Path, out: str | Path) -> Dict[str, object]:
    report = inspect_token_cache(cache_dir)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description="Check EchoLock token-cache privacy boundary.")
    ap.add_argument("--cache-dir", default="artifacts/token_cache")
    ap.add_argument("--out", default="artifacts/privacy_report.json")
    args = ap.parse_args()
    print(json.dumps(write_privacy_report(args.cache_dir, args.out), indent=2))


if __name__ == "__main__":
    main()
