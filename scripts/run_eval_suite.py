#!/usr/bin/env python3
"""Unified eval suite: run cross-domain, in-domain, batch infer, and group analysis.

Usage:
    python scripts/run_eval_suite.py --suite configs/experiments/cross_domain_eval.yaml
    python scripts/run_eval_suite.py --checkpoint ... --manifest ... --out ...  # single eval
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

import yaml


def _git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def _env_versions() -> Dict[str, str]:
    info = {}
    try:
        import torch
        info["torch"] = torch.__version__
        info["cuda_available"] = str(torch.cuda.is_available())
        if torch.cuda.is_available():
            info["cuda"] = torch.version.cuda or "unknown"
    except ImportError:
        pass
    try:
        import mamba_ssm
        info["mamba_ssm"] = getattr(mamba_ssm, "__version__", "installed")
    except ImportError:
        info["mamba_ssm"] = "not_installed"
    return info


def run_single_eval(checkpoint: str, manifest: str, config: str, out_dir: str, name: str, log_dir: Path) -> Dict[str, Any]:
    """Run one eval and return metrics."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"{name}.log"
    cmd = [sys.executable, "-m", "echolock.eval",
           "--config", config, "--checkpoint", checkpoint,
           "--manifest", manifest, "--out", str(out)]
    t0 = time.time()
    with open(log_path, "w") as f:
        proc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, text=True)
    elapsed = time.time() - t0
    metrics = {}
    mp = out / "metrics.json"
    if mp.exists():
        with open(mp) as f:
            metrics = json.load(f)
    metrics["_wall_time_s"] = round(elapsed, 1)
    metrics["_returncode"] = proc.returncode
    metrics["_log"] = str(log_path)
    return metrics


def run_single_batch_infer(checkpoint: str, manifest: str, out_path: str, name: str,
                           log_dir: Path, max_samples: int = 10) -> Dict[str, Any]:
    """Run batch infer and return summary."""
    log_path = log_dir / f"{name}.log"
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, "-m", "echolock.infer_batch",
           "--checkpoint", checkpoint, "--manifest", manifest,
           "--out", out_path, "--max-samples", str(max_samples)]
    t0 = time.time()
    with open(log_path, "w") as f:
        proc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, text=True)
    elapsed = time.time() - t0
    result = {"wall_time_s": round(elapsed, 1), "returncode": proc.returncode}
    if Path(out_path).exists():
        lines = Path(out_path).read_text().strip().split("\n")
        records = [json.loads(l) for l in lines if l.strip()]
        correct = sum(1 for r in records if r.get("correct"))
        result["total"] = len(records)
        result["correct"] = correct
        result["accuracy"] = correct / len(records) if records else 0.0
    return result


def run_suite(suite_path: str) -> None:
    with open(suite_path) as f:
        suite = yaml.safe_load(f)
    run_id = suite.get("run_id", f"eval_suite_{datetime.now().strftime('%Y%m%d_%H%M')}")
    base_dir = Path(suite.get("out_dir", f"artifacts/{run_id}"))
    base_dir.mkdir(parents=True, exist_ok=True)
    log_dir = base_dir / "logs"
    log_dir.mkdir(exist_ok=True)

    state = {
        "run_id": run_id,
        "status": "running",
        "started_at": datetime.now().isoformat(),
        "git_commit": _git_commit(),
        "environment": _env_versions(),
        "experiments": [],
    }

    for task in suite.get("tasks", []):
        kind = task.get("kind", "eval")
        name = task.get("name", "unnamed")
        print(f"Running: {name} ({kind})")
        if kind == "eval":
            metrics = run_single_eval(
                checkpoint=task["checkpoint"],
                manifest=task["manifest"],
                config=task.get("config", suite.get("default_config", "configs/smoke.yaml")),
                out_dir=str(base_dir / "evals" / name),
                name=name,
                log_dir=log_dir,
            )
            state["experiments"].append({"name": name, "kind": kind, "metrics": metrics})
        elif kind == "batch_infer":
            result = run_single_batch_infer(
                checkpoint=task["checkpoint"],
                manifest=task["manifest"],
                out_path=str(base_dir / "batch_infer" / f"{name}.jsonl"),
                name=name,
                log_dir=log_dir,
                max_samples=task.get("max_samples", 10),
            )
            state["experiments"].append({"name": name, "kind": kind, "result": result})
        else:
            print(f"  Unknown task kind: {kind}, skipping")

    state["status"] = "complete"
    state["finished_at"] = datetime.now().isoformat()
    with open(base_dir / "state.json", "w") as f:
        json.dump(state, f, indent=2)
    print(f"Suite complete. Results in {base_dir}")


def main():
    ap = argparse.ArgumentParser(description="Run eval suite from YAML config.")
    ap.add_argument("--suite", required=True, help="Path to suite YAML config.")
    args = ap.parse_args()
    run_suite(args.suite)


if __name__ == "__main__":
    main()
