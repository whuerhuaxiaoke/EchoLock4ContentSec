#!/usr/bin/env python3
"""Summarize multiple experiment results into a single Markdown table.

Usage:
    python scripts/summarize_experiments.py --experiments '[
        {"name": "CVoiceFake Mamba", "metrics_path": "artifacts/.../metrics.json"},
        {"name": "ASVspoof Mamba", "metrics_path": "artifacts/.../metrics.json"}
    ]' --out summary.md

    # Or from a directory:
    python scripts/summarize_experiments.py --dir artifacts/generalization_20260610_0100 --out summary.md
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd


def load_metrics(path: str | Path) -> Dict[str, Any]:
    with open(path) as f:
        return json.load(f)


def find_metrics_files(base_dir: Path) -> List[Dict[str, str]]:
    """Recursively find metrics.json files and infer experiment names."""
    results = []
    for p in sorted(base_dir.rglob("metrics.json")):
        rel = p.relative_to(base_dir)
        name = str(rel.parent) if rel.parent != Path(".") else p.stem
        results.append({"name": name, "metrics_path": str(p)})
    return results


def build_table(experiments: List[Dict[str, Any]]) -> str:
    rows = []
    for exp in experiments:
        m = load_metrics(exp["metrics_path"])
        rows.append({
            "Experiment": exp.get("name", ""),
            "Accuracy": m.get("accuracy"),
            "F1": m.get("f1"),
            "EER": m.get("eer"),
            "AUC": m.get("auc"),
            "Worst Group EER": m.get("worst_group_eer"),
            "N": m.get("num_samples"),
        })
    df = pd.DataFrame(rows)
    # Format numbers
    for col in ["Accuracy", "F1", "EER", "AUC", "Worst Group EER"]:
        df[col] = df[col].apply(lambda x: f"{x:.4f}" if x is not None and not pd.isna(x) else "N/A")
    return df.to_markdown(index=False)


def main():
    ap = argparse.ArgumentParser()
    group = ap.add_mutually_exclusive_group(required=True)
    group.add_argument("--experiments", type=str, help="JSON array of {name, metrics_path} objects")
    group.add_argument("--dir", type=str, help="Directory to recursively search for metrics.json")
    ap.add_argument("--out", type=str, help="Output file (default: stdout)")
    args = ap.parse_args()

    if args.experiments:
        experiments = json.loads(args.experiments)
    else:
        experiments = find_metrics_files(Path(args.dir))

    md = build_table(experiments)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        with open(args.out, "w") as f:
            f.write(md + "\n")
        print(f"Wrote {len(experiments)} experiments to {args.out}")
    else:
        print(md)


if __name__ == "__main__":
    main()
