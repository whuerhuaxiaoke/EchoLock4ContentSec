"""Unified experiment runner: train, eval, cross-domain, batch infer."""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from .registry import ExperimentSpec


def _python() -> str:
    return sys.executable


def run_eval(spec: ExperimentSpec, log_dir: Path) -> Dict[str, Any]:
    """Run echolock.eval and return metrics dict."""
    out = Path(spec.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"{spec.name}.log"
    cmd = [
        _python(), "-m", "echolock.eval",
        "--config", spec.config,
        "--checkpoint", spec.checkpoint,
        "--manifest", spec.manifest,
        "--out", str(out),
    ]
    t0 = time.time()
    with open(log_path, "w") as log_f:
        proc = subprocess.run(cmd, stdout=log_f, stderr=subprocess.STDOUT, text=True)
    elapsed = time.time() - t0
    metrics_path = out / "metrics.json"
    metrics = {}
    if metrics_path.exists():
        with open(metrics_path) as f:
            metrics = json.load(f)
    metrics["_wall_time_s"] = round(elapsed, 1)
    metrics["_returncode"] = proc.returncode
    metrics["_log"] = str(log_path)
    return metrics


def run_batch_infer(spec: ExperimentSpec, log_dir: Path) -> Dict[str, Any]:
    """Run batch inference and return summary."""
    out = Path(spec.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"{spec.name}.log"
    cmd = [
        _python(), "-m", "echolock.infer_batch",
        "--checkpoint", spec.checkpoint,
        "--manifest", spec.manifest,
        "--out", str(out / "batch_infer.jsonl"),
        "--max-samples", str(spec.extra.get("max_samples", 10)),
    ]
    t0 = time.time()
    with open(log_path, "w") as log_f:
        proc = subprocess.run(cmd, stdout=log_f, stderr=subprocess.STDOUT, text=True)
    elapsed = time.time() - t0
    result = {"wall_time_s": round(elapsed, 1), "returncode": proc.returncode}
    jsonl_path = out / "batch_infer.jsonl"
    if jsonl_path.exists():
        lines = jsonl_path.read_text().strip().split("\n")
        records = [json.loads(l) for l in lines if l.strip()]
        correct = sum(1 for r in records if r.get("correct"))
        result["total"] = len(records)
        result["correct"] = correct
        result["accuracy"] = correct / len(records) if records else 0.0
    return result


def run_train(spec: ExperimentSpec, log_dir: Path) -> Dict[str, Any]:
    """Run echolock.train and return checkpoint info."""
    log_path = log_dir / f"{spec.name}.log"
    cmd = [
        _python(), "-m", "echolock.train",
        "--config", spec.config,
    ]
    t0 = time.time()
    with open(log_path, "w") as log_f:
        proc = subprocess.run(cmd, stdout=log_f, stderr=subprocess.STDOUT, text=True)
    elapsed = time.time() - t0
    result = {"wall_time_s": round(elapsed, 1), "returncode": proc.returncode}
    # Try to read checkpoint metadata
    import torch
    cfg_path = Path(spec.config)
    # out_dir comes from config
    from echolock.config import load_config
    cfg = load_config(spec.config)
    ckpt_path = Path(cfg["train"]["out_dir"]) / "checkpoint.pt"
    if ckpt_path.exists():
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        result["sequence_backend"] = ckpt.get("sequence_backend", "unknown")
        result["frontend_name"] = ckpt.get("frontend_name", "unknown")
        result["history"] = ckpt.get("history", [])
    return result
