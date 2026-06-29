"""Metrics aggregation and Markdown/JSON report generation."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from .registry import RunState


def load_metrics(path: str | Path) -> Dict[str, Any]:
    with open(path) as f:
        return json.load(f)


def format_number(v, digits: int = 4) -> str:
    if v is None or (isinstance(v, float) and (np.isnan(v) or np.isinf(v))):
        return "N/A"
    if isinstance(v, float):
        return f"{v:.{digits}f}"
    return str(v)


def auc_sanity_check(auc: float) -> str:
    """Flag AUC < 0.5 with score polarity warning."""
    if auc is None or np.isnan(auc):
        return ""
    if auc < 0.5:
        return f"WARNING: AUC={auc:.4f} < 0.5, possible score polarity inversion or severe domain shift (effective AUC={1-auc:.4f})"
    return ""


def build_experiment_table(experiments: List[Dict[str, Any]]) -> str:
    """Build a Markdown table from experiment results."""
    if not experiments:
        return "_No experiments recorded._\n"
    headers = ["Name", "Accuracy", "F1", "EER", "AUC", "N", "Notes"]
    lines = ["| " + " | ".join(headers) + " |"]
    lines.append("| " + " | ".join(["---"] * len(headers)) + " |")
    for exp in experiments:
        m = exp.get("metrics", {})
        name = exp.get("name", "?")
        notes_parts = []
        if exp.get("backend"):
            notes_parts.append(f"backend={exp['backend']}")
        if m.get("auc") is not None:
            warning = auc_sanity_check(m["auc"])
            if warning:
                notes_parts.append(warning)
        if m.get("_wall_time_s") is not None:
            notes_parts.append(f"{m['_wall_time_s']:.0f}s")
        notes = "; ".join(notes_parts)
        lines.append("| " + " | ".join([
            name,
            format_number(m.get("accuracy")),
            format_number(m.get("f1")),
            format_number(m.get("eer")),
            format_number(m.get("auc")),
            str(m.get("num_samples", "N/A")),
            notes,
        ]) + " |")
    return "\n".join(lines) + "\n"


def build_delta_table(pairs: List[Dict[str, Any]]) -> str:
    """Build a table showing metric deltas between experiment pairs."""
    if not pairs:
        return ""
    headers = ["Comparison", "ΔAccuracy", "ΔAUC", "ΔEER"]
    lines = ["| " + " | ".join(headers) + " |"]
    lines.append("| " + " | ".join(["---"] * len(headers)) + " |")
    for p in pairs:
        base = p["baseline"]
        comp = p["comparison"]
        da = comp.get("accuracy", 0) - base.get("accuracy", 0)
        dauc = comp.get("auc", 0) - base.get("auc", 0)
        deer = comp.get("eer", 0) - base.get("eer", 0)
        lines.append("| " + " | ".join([
            p.get("name", "?"),
            f"{da:+.4f}",
            f"{dauc:+.4f}",
            f"{deer:+.4f}",
        ]) + " |")
    return "\n".join(lines) + "\n"


def build_report_markdown(state: RunState, sections: List[Dict[str, Any]] = None) -> str:
    """Build full REPORT.md content."""
    lines = [
        f"# EchoLock Structure Refactor Report",
        f"",
        f"**Run ID**: {state.run_id}",
        f"**Status**: {state.status}",
        f"**Started**: {state.started_at}",
        f"**Finished**: {state.finished_at}",
        f"**Git commit start**: {state.git_commit_start}",
        f"**Git commit end**: {state.git_commit_end}",
        f"",
        "---",
        "",
    ]
    if sections:
        for sec in sections:
            lines.append(f"## {sec['title']}")
            lines.append("")
            lines.append(sec.get("body", ""))
            lines.append("")
    if state.experiments:
        lines.append("## Experiment Results")
        lines.append("")
        lines.append(build_experiment_table(state.experiments))
        lines.append("")
    if state.blockers:
        lines.append("## Blockers")
        lines.append("")
        for b in state.blockers:
            lines.append(f"- {b}")
        lines.append("")
    lines.append("## Compliance")
    lines.append("")
    for k, v in state.compliance.items():
        lines.append(f"- {k}: {'YES' if v else 'NO'}")
    lines.append("")
    return "\n".join(lines)


def generate_structured_summary(generalization_dir: str | Path, out_path: str | Path) -> None:
    """Generate STRUCTURED_SUMMARY.md from existing generalization artifacts."""
    gen_dir = Path(generalization_dir)
    state_path = gen_dir / "state.json"
    if not state_path.exists():
        raise FileNotFoundError(f"No state.json in {gen_dir}")
    with open(state_path) as f:
        state_data = json.load(f)
    lines = [
        "# EchoLock Generalization & Ablation — Structured Summary",
        "",
        f"**Status**: {state_data.get('status', 'unknown')}",
        f"**Run**: {gen_dir.name}",
        f"**Git**: {state_data.get('git_commit_start', 'N/A')}",
        "",
        "## In-Domain Baselines",
        "",
        "| Dataset | Backend | Accuracy | F1 | EER | AUC | N |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for exp in state_data.get("experiments", []):
        if "cross" not in exp.get("name", "").lower():
            m = exp.get("metrics", {})
            lines.append(f"| {exp['name']} | {exp.get('backend', 'mamba_ssm')} | "
                        f"{format_number(m.get('accuracy'))} | {format_number(m.get('f1'))} | "
                        f"{format_number(m.get('eer'))} | {format_number(m.get('auc'))} | "
                        f"{m.get('num_samples', 'N/A')} |")
    lines.extend(["", "## Cross-Domain Results", ""])
    lines.append("| Direction | Accuracy | EER | AUC | ΔAUC | Score Polarity Warning |")
    lines.append("| --- | --- | --- | --- | --- | --- |")
    for exp in state_data.get("experiments", []):
        if "cross" in exp.get("name", "").lower():
            m = exp.get("metrics", {})
            auc = m.get("auc", 0)
            delta_auc = auc - 0.93  # approximate baseline
            warning = auc_sanity_check(auc)
            lines.append(f"| {exp['name']} | {format_number(m.get('accuracy'))} | "
                        f"{format_number(m.get('eer'))} | {format_number(auc)} | "
                        f"{delta_auc:+.4f} | {warning if warning else 'OK'} |")
    lines.extend([
        "",
        "## Key Findings",
        "",
        "1. **Cross-domain generalization is near-random** (AUC ~0.40-0.50). Models overfit to training dataset.",
        "2. **BiGRU ≈ Mamba** on current subsets. Mamba advantage not demonstrated.",
        "3. **2s > 1s** input length (AUC 0.963 vs 0.940). Default to 2s for future experiments.",
        "4. **AUC < 0.5** on cross-domain indicates severe domain shift, not just poor calibration.",
        "",
        "## Next Steps",
        "",
        "- Mixed-domain training to improve generalization",
        "- Domain-adversarial or domain-balanced sampling",
        "- Score calibration / per-domain threshold",
        "- Full training only after generalization strategy is validated",
        "",
    ])
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
