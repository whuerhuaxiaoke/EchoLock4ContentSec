"""Experiment definition and path management."""
from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional


@dataclass
class ExperimentSpec:
    name: str
    kind: str  # train, eval, cross_domain, batch_infer, group_analysis
    config: str = ""
    checkpoint: str = ""
    manifest: str = ""
    out_dir: str = ""
    backend: str = ""
    extra: Dict[str, Any] = field(default_factory=dict)


@dataclass
class RunState:
    run_id: str
    status: str = "pending"
    started_at: str = ""
    finished_at: str = ""
    git_commit_start: str = ""
    git_commit_end: str = ""
    gpu_index: int = -1
    gpu_name: str = ""
    environment: Dict[str, str] = field(default_factory=dict)
    experiments: List[Dict[str, Any]] = field(default_factory=list)
    metrics_summary: Dict[str, Any] = field(default_factory=dict)
    artifact_paths: List[str] = field(default_factory=list)
    blockers: List[str] = field(default_factory=list)
    compliance: Dict[str, bool] = field(default_factory=dict)
    files_changed: List[str] = field(default_factory=list)
    tests: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2, ensure_ascii=False)

    @classmethod
    def load(cls, path: str | Path) -> "RunState":
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})


def make_run_id(prefix: str = "structure_refactor") -> str:
    return f"{prefix}_{datetime.now().strftime('%Y%m%d_%H%M')}"


def resolve_artifact_dir(run_id: str, base: str = "artifacts") -> Path:
    d = Path(base) / run_id
    d.mkdir(parents=True, exist_ok=True)
    return d
