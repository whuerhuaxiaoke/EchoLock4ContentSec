from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any, Dict

import yaml


def _deep_update(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    out = deepcopy(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_update(out[key], value)
        else:
            out[key] = value
    return out


def default_config() -> Dict[str, Any]:
    return {
        "seed": 1337,
        "sample_rate": 16000,
        "frontend": {
            "name": "auto",
            "num_codebooks": 4,
            "num_bins": 128,
            "frame_ms": 25.0,
            "hop_ms": 10.0,
            "cache_dir": "artifacts/token_cache",
            "use_cache": True,
        },
        "data": {
            "train_manifest": "data/smoke/train.csv",
            "dev_manifest": "data/smoke/dev.csv",
            "eval_manifest": "data/smoke/eval.csv",
            "max_seconds": 4.0,
            "batch_size": 8,
            "num_workers": 0,
            "augment": True,
        },
        "model": {
            "num_codebooks": 4,
            "vocab_size": 128,
            "embed_dim": 48,
            "hidden_dim": 96,
            "num_layers": 2,
            "dropout": 0.1,
            "packing": "shuffle_aware",
        },
        "train": {
            "epochs": 3,
            "lr": 0.001,
            "weight_decay": 0.0001,
            "threshold": 0.5,
            "device": "auto",
            "out_dir": "artifacts/smoke",
            "log_every": 10,
            "lambda_bce": 1.0,
            "lambda_supcon": 0.0,
            "lambda_ebm": 0.0,
        },
    }


def load_config(path: str | Path | None) -> Dict[str, Any]:
    cfg = default_config()
    if path:
        with open(path, "r", encoding="utf-8") as f:
            user_cfg = yaml.safe_load(f) or {}
        cfg = _deep_update(cfg, user_cfg)
    cfg["frontend"]["num_codebooks"] = int(cfg["frontend"]["num_codebooks"])
    cfg["frontend"]["num_bins"] = int(cfg["frontend"]["num_bins"])
    cfg["model"]["num_codebooks"] = int(cfg["model"].get("num_codebooks", cfg["frontend"]["num_codebooks"]))
    cfg["model"]["vocab_size"] = int(cfg["model"].get("vocab_size", cfg["frontend"]["num_bins"]))
    return cfg


def save_resolved_config(config: Dict[str, Any], path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(config, f, sort_keys=False)


def resolve_device(requested: str = "auto"):
    import torch

    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(requested)
