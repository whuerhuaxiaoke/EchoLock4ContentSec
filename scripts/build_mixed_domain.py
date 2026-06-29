#!/usr/bin/env python3
"""Build mixed-domain dataset from CVoiceFake + ASVspoof balanced subsets.

Usage:
    python scripts/build_mixed_domain.py
    python scripts/build_mixed_domain.py --project-root /path/to/project --seed 42
"""
import argparse
import json
import sys
from pathlib import Path
import pandas as pd


def sample_balanced(df, per_label, seed):
    """Sample per_label from each class."""
    if per_label <= 0:
        return pd.DataFrame(columns=df.columns)
    parts = []
    for label in ["bonafide", "spoof"]:
        sub = df[df["label"] == label]
        n = min(per_label, len(sub))
        parts.append(sub.sample(n=n, random_state=seed))
    return pd.concat(parts).sample(frac=1, random_state=seed).reset_index(drop=True)


def build_mixed_domain(
    project_root: Path,
    cv_dir: Path,
    asv_dir: Path,
    out_dir: Path,
    seed: int,
    train_cv_per_label: int = 1000,
    train_asv_per_label: int = 1000,
    dev_cv_per_label: int = 400,
    dev_asv_per_label: int = 200,
    eval_combined_cv_per_label: int = 400,
    eval_combined_asv_per_label: int = 300,
    eval_cv_per_label: int = 400,
    eval_asv_per_label: int = 300,
):
    out_dir.mkdir(parents=True, exist_ok=True)

    splits = {
        "train": (train_cv_per_label, train_asv_per_label),
        "dev": (dev_cv_per_label, dev_asv_per_label),
    }
    eval_splits = {
        "eval_combined": (eval_combined_cv_per_label, eval_combined_asv_per_label),
        "eval_cvoicefake": (eval_cv_per_label, 0),
        "eval_asvspoof": (0, eval_asv_per_label),
    }

    report = {"seed": seed, "splits": {}, "paths": {
        "cv_dir": str(cv_dir),
        "asv_dir": str(asv_dir),
        "out_dir": str(out_dir),
    }}

    for split_name, (cv_n, asv_n) in {**splits, **eval_splits}.items():
        if split_name.startswith("eval"):
            src_split = "eval"
        else:
            src_split = split_name

        cv_src = pd.read_csv(cv_dir / f"{src_split}.csv")
        asv_src = pd.read_csv(asv_dir / f"{src_split}.csv")

        cv_sampled = sample_balanced(cv_src, cv_n, seed)
        asv_sampled = sample_balanced(asv_src, asv_n, seed)

        mixed = pd.concat([cv_sampled, asv_sampled], ignore_index=True)
        mixed = mixed.sample(frac=1, random_state=seed).reset_index(drop=True)

        out_path = out_dir / f"{split_name}.csv"
        mixed.to_csv(out_path, index=False)

        label_dist = mixed["label"].value_counts().to_dict()
        domain_dist = mixed["domain"].value_counts().to_dict()
        report["splits"][split_name] = {
            "total": len(mixed),
            "labels": label_dist,
            "domains": domain_dist,
            "cv_sampled": len(cv_sampled),
            "asv_sampled": len(asv_sampled),
            "output": str(out_path),
        }
        print(f"{split_name}: {len(mixed)} samples, labels={label_dist}, domains={domain_dist}")

    report_path = out_dir / "sampling_report.json"
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"\nReport: {report_path}")
    return report


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--project-root", type=Path, default=Path.cwd(),
                     help="Project root directory (default: cwd)")
    ap.add_argument("--cv-dir", type=Path, default=None,
                     help="CVoiceFake balanced subset dir (default: PROJECT/data/mnt/data/zw/EchoLock4ContentSec-main/data/CVoiceFake_small)")
    ap.add_argument("--asv-dir", type=Path, default=None,
                     help="ASVspoof balanced subset dir (default: PROJECT/data/asvspoof_hf/real_protocol_subset_large)")
    ap.add_argument("--out-dir", type=Path, default=None,
                     help="Output directory (default: PROJECT/data/mixed_domain/cvoice_asv_balanced_v1)")
    ap.add_argument("--seed", type=int, default=20260617)
    ap.add_argument("--train-cv-per-label", type=int, default=320)
    ap.add_argument("--train-asv-per-label", type=int, default=320)
    ap.add_argument("--dev-cv-per-label", type=int, default=120)
    ap.add_argument("--dev-asv-per-label", type=int, default=120)
    ap.add_argument("--eval-combined-cv-per-label", type=int, default=160)
    ap.add_argument("--eval-combined-asv-per-label", type=int, default=160)
    ap.add_argument("--eval-cv-per-label", type=int, default=160)
    ap.add_argument("--eval-asv-per-label", type=int, default=160)
    args = ap.parse_args()

    project = args.project_root.resolve()
    cv_dir = args.cv_dir or project / "data" / "CVoiceFake_small" / "balanced_subset"
    asv_dir = args.asv_dir or project / "data" / "asvspoof_hf" / "real_protocol_subset"
    out_dir = args.out_dir or project / "data" / "mixed_domain" / "cvoice_asv_balanced_v1"

    build_mixed_domain(
        project_root=project,
        cv_dir=cv_dir,
        asv_dir=asv_dir,
        out_dir=out_dir,
        seed=args.seed,
        train_cv_per_label=args.train_cv_per_label,
        train_asv_per_label=args.train_asv_per_label,
        dev_cv_per_label=args.dev_cv_per_label,
        dev_asv_per_label=args.dev_asv_per_label,
        eval_combined_cv_per_label=args.eval_combined_cv_per_label,
        eval_combined_asv_per_label=args.eval_combined_asv_per_label,
        eval_cv_per_label=args.eval_cv_per_label,
        eval_asv_per_label=args.eval_asv_per_label,
    )


if __name__ == "__main__":
    main()
