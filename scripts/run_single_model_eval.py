#!/usr/bin/env python3
"""Run robustness eval for a single model across corruption manifests.

Usage:
    python scripts/run_single_model_eval.py \
        --manifest-dir artifacts/noise_aug_bigru_20260611/corruption_manifest \
        --checkpoint artifacts/noise_aug_bigru_20260611/mixed_bigru_noise_aug/checkpoint.pt \
        --config configs/experiments/mixed_domain_bigru_2s_noise_aug.yaml \
        --out-dir artifacts/noise_aug_bigru_20260611/evals \
        --gpu 4
"""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path


def run_eval(checkpoint, manifest, config, out_dir, gpu, log_dir, name):
    metrics_path = os.path.join(out_dir, "metrics.json")
    if os.path.exists(metrics_path):
        print(f"  SKIP {name} (already done)")
        with open(metrics_path) as f:
            return json.load(f)

    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)
    log_path = os.path.join(log_dir, f"{name}.log")

    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu)

    cmd = [sys.executable, "-m", "echolock.eval",
           "--config", config, "--checkpoint", checkpoint,
           "--manifest", manifest, "--out", out_dir]

    t0 = time.time()
    with open(log_path, "w") as f:
        proc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, text=True, env=env)
    elapsed = time.time() - t0

    metrics = {}
    if os.path.exists(metrics_path):
        with open(metrics_path) as f:
            metrics = json.load(f)
    metrics["_wall_time_s"] = round(elapsed, 1)
    metrics["_returncode"] = proc.returncode
    metrics["_log"] = log_path
    if proc.returncode != 0:
        print(f"  FATAL: {name} returned {proc.returncode}, see {log_path}")
        raise RuntimeError(f"Eval {name} failed with returncode {proc.returncode}")
    return metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest-dir", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--corruptions", default=None)
    args = parser.parse_args()

    manifest_dir = Path(args.manifest_dir)
    out_dir = Path(args.out_dir)
    log_dir = out_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    if args.corruptions:
        corruptions = [c.strip() for c in args.corruptions.split(",")]
        manifest_files = [manifest_dir / f"eval_{c}.csv" for c in corruptions]
        manifest_files = [f for f in manifest_files if f.exists()]
    else:
        manifest_files = sorted(manifest_dir.glob("eval_*.csv"))
        manifest_files = [f for f in manifest_files if "combined" not in f.name]

    print(f"Found {len(manifest_files)} corruption manifests")
    for f in manifest_files:
        print(f"  {f.name}")

    all_metrics = {}
    for mf in manifest_files:
        corruption = mf.stem.replace("eval_", "")
        print(f"\n=== {corruption} ===")
        out = out_dir / corruption
        metrics = run_eval(
            args.checkpoint, str(mf), args.config,
            str(out), args.gpu, str(log_dir), corruption
        )
        all_metrics[corruption] = metrics
        auc = metrics.get("auc", "N/A")
        eer = metrics.get("eer", "N/A")
        acc = metrics.get("accuracy", "N/A")
        if isinstance(auc, float):
            auc = f"{auc:.4f}"
        if isinstance(eer, float):
            eer = f"{eer:.4f}"
        if isinstance(acc, float):
            acc = f"{acc:.4f}"
        print(f"    AUC={auc}, EER={eer}, Acc={acc}")

    combined_path = out_dir / "all_metrics.json"
    with open(combined_path, "w") as f:
        json.dump(all_metrics, f, indent=2)
    print(f"\nWrote combined metrics: {combined_path}")

    print("\n=== Summary ===")
    print(f"{'Corruption':<20} {'AUC':>8} {'EER':>8} {'Acc':>8}")
    print("-" * 50)
    for corr, m in all_metrics.items():
        auc = m.get("auc", "N/A")
        eer = m.get("eer", "N/A")
        acc = m.get("accuracy", "N/A")
        if isinstance(auc, float):
            auc = f"{auc:.4f}"
        if isinstance(eer, float):
            eer = f"{eer:.4f}"
        if isinstance(acc, float):
            acc = f"{acc:.4f}"
        print(f"{corr:<20} {auc:>8} {eer:>8} {acc:>8}")


if __name__ == "__main__":
    main()
