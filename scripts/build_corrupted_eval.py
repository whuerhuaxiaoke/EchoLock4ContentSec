#!/usr/bin/env python3
"""Build corrupted evaluation manifests and audio for robustness benchmarking.

Usage:
    python scripts/build_corrupted_eval.py \
        --manifest data/mixed_domain/cvoice_asv_balanced_v1/eval_combined.csv \
        --out-dir artifacts/robustness_20260611_2300/corruption_manifest \
        --audio-out-dir artifacts/robustness_20260611_2300/corrupted_audio \
        --subset-per-domain-label 100 \
        --corruptions clean,resample_8k,noise_snr20,noise_snr10,noise_snr5,dropout_1pct,dropout_3pct,clipping_mild \
        --seed 20260611
"""

import argparse
import csv
import json
import os
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from echolock.data.corruptions import CORRUPTIONS

# Stable seed offset per corruption name (deterministic, cross-process reproducible)
CORRUPTION_SEED_OFFSETS = {name: i * 10000 for i, name in enumerate(sorted(CORRUPTIONS.keys()))}


def load_manifest(path: str) -> list[dict]:
    with open(path, "r") as f:
        reader = csv.DictReader(f)
        return list(reader)


def subset_manifest(rows: list[dict], per_domain_label: int, seed: int) -> list[dict]:
    """Sample balanced subset: per_domain_label per (domain, label) pair."""
    rng = np.random.RandomState(seed)
    groups = {}
    for row in rows:
        key = (row.get("domain", "unknown"), row.get("label", "unknown"))
        groups.setdefault(key, []).append(row)

    subset = []
    for key, group in groups.items():
        n = min(per_domain_label, len(group))
        indices = rng.choice(len(group), size=n, replace=False)
        for i in indices:
            subset.append(group[i])

    # Sort by utt_id for determinism
    subset.sort(key=lambda r: r["utt_id"])
    return subset


def apply_corruption(wav: np.ndarray, sr: int, corruption_name: str, seed: int) -> np.ndarray:
    """Apply corruption to waveform."""
    if corruption_name == "clean":
        return wav
    func = CORRUPTIONS.get(corruption_name)
    if func is None:
        raise ValueError(f"Unknown corruption: {corruption_name}")
    return func(wav, sr, seed)


def process_row(row: dict, corruptions: list[str], audio_out_dir: str,
                seed_base: int, idx: int) -> list[dict]:
    """Process a single row through all corruptions, return new manifest rows."""
    source_path = row["path"]
    source_utt_id = row["utt_id"]
    results = []

    # Load audio once
    try:
        wav, sr = sf.read(source_path, dtype="float32")
    except Exception as e:
        print(f"  ERROR loading {source_utt_id}: {e}")
        # Return error entries for each corruption
        for corr in corruptions:
            results.append({
                **row,
                "utt_id": f"{source_utt_id}__corr_{corr}",
                "corruption": corr,
                "corruption_params": json.dumps({"error": str(e)}),
                "source_utt_id": source_utt_id,
                "source_path": source_path,
                "path": "",
                "status": "error",
            })
        return results

    for corr in corruptions:
        new_utt_id = f"{source_utt_id}__corr_{corr}"
        corr_seed = seed_base + idx * 100 + CORRUPTION_SEED_OFFSETS.get(corr, 0)

        if corr == "clean":
            # Clean: reference original path
            results.append({
                **row,
                "utt_id": new_utt_id,
                "corruption": corr,
                "corruption_params": "{}",
                "source_utt_id": source_utt_id,
                "source_path": source_path,
                "path": source_path,
                "status": "ok",
            })
        else:
            # Generate corrupted audio
            out_path = os.path.join(audio_out_dir, corr, f"{new_utt_id}.wav")
            if os.path.exists(out_path):
                # Already done, skip
                results.append({
                    **row,
                    "utt_id": new_utt_id,
                    "corruption": corr,
                    "corruption_params": json.dumps({"seed": corr_seed, "cached": True}),
                    "source_utt_id": source_utt_id,
                    "source_path": source_path,
                    "path": out_path,
                    "status": "ok",
                })
                continue

            try:
                corr_wav = apply_corruption(wav, sr, corr, corr_seed)
                os.makedirs(os.path.dirname(out_path), exist_ok=True)
                sf.write(out_path, corr_wav, sr)
                # Build detailed corruption_params
                params = {"seed": corr_seed}
                if corr == "resample_8k":
                    params["roundtrip"] = f"{sr}->8000->{sr}"
                    params["output_length"] = len(corr_wav) if corr_wav.ndim == 1 else corr_wav.shape[-1]
                    params["input_length"] = len(wav) if wav.ndim == 1 else wav.shape[-1]
                results.append({
                    **row,
                    "utt_id": new_utt_id,
                    "corruption": corr,
                    "corruption_params": json.dumps(params),
                    "source_utt_id": source_utt_id,
                    "source_path": source_path,
                    "path": out_path,
                    "status": "ok",
                })
            except Exception as e:
                print(f"  ERROR {source_utt_id} x {corr}: {e}")
                results.append({
                    **row,
                    "utt_id": new_utt_id,
                    "corruption": corr,
                    "corruption_params": json.dumps({"seed": corr_seed, "error": str(e)}),
                    "source_utt_id": source_utt_id,
                    "source_path": source_path,
                    "path": "",
                    "status": "error",
                })

    return results


def main():
    parser = argparse.ArgumentParser(description="Build corrupted eval manifests")
    parser.add_argument("--manifest", required=True, help="Input clean manifest CSV")
    parser.add_argument("--out-dir", required=True, help="Output manifest directory")
    parser.add_argument("--audio-out-dir", required=True, help="Output corrupted audio directory")
    parser.add_argument("--subset-per-domain-label", type=int, default=100,
                        help="Max samples per (domain, label) pair")
    parser.add_argument("--corruptions", default="clean,resample_8k,noise_snr20,noise_snr10,noise_snr5,dropout_1pct,dropout_3pct,clipping_mild",
                        help="Comma-separated corruption names")
    parser.add_argument("--seed", type=int, default=20260611, help="Random seed")
    args = parser.parse_args()

    corruptions = [c.strip() for c in args.corruptions.split(",")]
    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs(args.audio_out_dir, exist_ok=True)

    # Load and subset manifest
    print(f"Loading manifest: {args.manifest}")
    rows = load_manifest(args.manifest)
    print(f"  Total rows: {len(rows)}")

    subset = subset_manifest(rows, args.subset_per_domain_label, args.seed)
    print(f"  Subset rows: {len(subset)}")

    # Count by domain/label
    from collections import Counter
    dl_counts = Counter((r.get("domain", "?"), r.get("label", "?")) for r in subset)
    for (d, l), c in sorted(dl_counts.items()):
        print(f"    {d}/{l}: {c}")

    # Process all rows through all corruptions
    all_results = []
    corruption_report = {"total": len(subset), "errors": [], "corruption_counts": {}}
    for i, row in enumerate(subset):
        if (i + 1) % 50 == 0:
            print(f"  Processing {i+1}/{len(subset)}...")
        results = process_row(row, corruptions, args.audio_out_dir, args.seed, i)
        all_results.extend(results)
        for r in results:
            if r["status"] == "error":
                corruption_report["errors"].append(r["utt_id"])

    # Count by corruption
    for r in all_results:
        corr = r["corruption"]
        corruption_report["corruption_counts"][corr] = corruption_report["corruption_counts"].get(corr, 0) + 1

    # Write per-corruption manifests
    from collections import defaultdict
    by_corr = defaultdict(list)
    for r in all_results:
        by_corr[r["corruption"]].append(r)

    # All extra fields
    extra_fields = ["corruption", "corruption_params", "source_utt_id", "source_path", "status"]
    base_fields = ["utt_id", "path", "label", "attack", "domain", "language", "codec", "replay", "split", "transcript"]
    fieldnames = base_fields + extra_fields

    for corr, corr_rows in by_corr.items():
        out_path = os.path.join(args.out_dir, f"eval_{corr}.csv")
        with open(out_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(corr_rows)
        print(f"  Wrote {out_path} ({len(corr_rows)} rows)")

    # Write combined manifest
    combined_path = os.path.join(args.out_dir, "eval_corrupted_combined.csv")
    with open(combined_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(all_results)
    print(f"  Wrote combined: {combined_path} ({len(all_results)} rows)")

    # Write corruption report
    report_path = os.path.join(args.out_dir, "corruption_report.json")
    with open(report_path, "w") as f:
        json.dump(corruption_report, f, indent=2)
    print(f"  Report: {report_path}")

    # Summary
    error_count = len(corruption_report["errors"])
    ok_count = sum(1 for r in all_results if r["status"] == "ok")
    print(f"\nDone: {ok_count} ok, {error_count} errors")
    if error_count > 0:
        print(f"  First errors: {corruption_report['errors'][:5]}")


if __name__ == "__main__":
    main()
