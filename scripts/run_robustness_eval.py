#!/usr/bin/env python3
"""Run robustness eval for each corruption manifest against Mamba and BiGRU checkpoints.

Usage:
    python scripts/run_robustness_eval.py \
        --manifest-dir artifacts/robustness_20260611_2300/corruption_manifest \
        --mamba-checkpoint artifacts/mixed_domain_20260610_1205/mixed_mamba/checkpoint.pt \
        --bigru-checkpoint artifacts/mixed_domain_20260610_1205/mixed_bigru/checkpoint.pt \
        --mamba-config configs/experiments/mixed_domain_mamba_2s.yaml \
        --bigru-config configs/experiments/mixed_domain_bigru_2s.yaml \
        --out-dir artifacts/robustness_20260611_2300/evals \
        --gpu 0
"""

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path


def run_eval(checkpoint: str, manifest: str, config: str, out_dir: str,
             gpu: int, log_dir: str, name: str) -> dict:
    """Run a single eval, skip if metrics.json exists."""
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
    parser = argparse.ArgumentParser(description="Run robustness eval")
    parser.add_argument("--manifest-dir", required=True, help="Directory with per-corruption manifests")
    parser.add_argument("--mamba-checkpoint", required=True)
    parser.add_argument("--bigru-checkpoint", required=True)
    parser.add_argument("--mamba-config", required=True)
    parser.add_argument("--bigru-config", required=True)
    parser.add_argument("--out-dir", required=True, help="Base output directory for evals")
    parser.add_argument("--gpu", type=int, default=0, help="GPU index to use")
    parser.add_argument("--corruptions", default=None, help="Comma-separated list of corruptions to eval (default: all)")
    args = parser.parse_args()

    manifest_dir = Path(args.manifest_dir)
    out_dir = Path(args.out_dir)
    log_dir = out_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    # Find corruption manifests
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

    # Run evals
    all_metrics = {}
    for mf in manifest_files:
        corruption = mf.stem.replace("eval_", "")
        print(f"\n=== {corruption} ===")

        # Mamba
        mamba_out = out_dir / "mamba" / corruption
        print(f"  Mamba eval...")
        mamba_metrics = run_eval(
            args.mamba_checkpoint, str(mf), args.mamba_config,
            str(mamba_out), args.gpu, str(log_dir), f"mamba_{corruption}"
        )
        all_metrics[f"mamba_{corruption}"] = mamba_metrics
        print(f"    AUC={mamba_metrics.get('auc', 'N/A')}, EER={mamba_metrics.get('eer', 'N/A')}")

        # BiGRU
        bigru_out = out_dir / "bigru" / corruption
        print(f"  BiGRU eval...")
        bigru_metrics = run_eval(
            args.bigru_checkpoint, str(mf), args.bigru_config,
            str(bigru_out), args.gpu, str(log_dir), f"bigru_{corruption}"
        )
        all_metrics[f"bigru_{corruption}"] = bigru_metrics
        print(f"    AUC={bigru_metrics.get('auc', 'N/A')}, EER={bigru_metrics.get('eer', 'N/A')}")

    # Write combined metrics
    combined_path = out_dir / "all_metrics.json"
    with open(combined_path, "w") as f:
        json.dump(all_metrics, f, indent=2)
    print(f"\nWrote combined metrics: {combined_path}")

    # Summary table
    print("\n=== Summary ===")
    print(f"{'Model':<10} {'Corruption':<20} {'AUC':>8} {'EER':>8} {'Acc':>8}")
    print("-" * 60)
    for key, m in all_metrics.items():
        model, corr = key.split("_", 1)
        auc = m.get("auc", "N/A")
        eer = m.get("eer", "N/A")
        acc = m.get("accuracy", "N/A")
        if isinstance(auc, float):
            auc = f"{auc:.4f}"
        if isinstance(eer, float):
            eer = f"{eer:.4f}"
        if isinstance(acc, float):
            acc = f"{acc:.4f}"
        print(f"{model:<10} {corr:<20} {auc:>8} {eer:>8} {acc:>8}")


if __name__ == "__main__":
    main()
