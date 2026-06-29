from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, roc_curve

DEFAULT_GROUP_COLS = ("domain", "attack", "codec", "replay")


def _json_number(value):
    if pd.isna(value):
        return None
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    return value


def _arrays(y_true, y_score):
    return np.asarray(y_true).astype(int), np.asarray(y_score).astype(float)


def compute_eer(y_true, y_score) -> float:
    y_true, y_score = _arrays(y_true, y_score)
    if len(np.unique(y_true)) < 2:
        return float("nan")
    fpr, tpr, _ = roc_curve(y_true, y_score)
    fnr = 1.0 - tpr
    idx = int(np.nanargmin(np.abs(fpr - fnr)))
    return float((fpr[idx] + fnr[idx]) / 2.0)


def compute_eer_threshold(y_true, y_score) -> float:
    y_true, y_score = _arrays(y_true, y_score)
    if len(np.unique(y_true)) < 2:
        return float("nan")
    fpr, tpr, thresholds = roc_curve(y_true, y_score)
    fnr = 1.0 - tpr
    idx = int(np.nanargmin(np.abs(fpr - fnr)))
    return float(thresholds[idx])


def compute_auc(y_true, y_score) -> float:
    y_true, y_score = _arrays(y_true, y_score)
    if len(np.unique(y_true)) < 2:
        return float("nan")
    return float(roc_auc_score(y_true, y_score))


def compute_f1_acc(y_true, y_score, threshold: float = 0.5) -> dict:
    y_true, y_score = _arrays(y_true, y_score)
    y_pred = (y_score >= threshold).astype(int)
    accuracy = float(accuracy_score(y_true, y_pred))
    return {
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "acc": accuracy,
        "accuracy": accuracy,
    }


def compute_metrics(y_true, y_score, threshold: float = 0.5) -> dict:
    y_true, y_score = _arrays(y_true, y_score)
    out = compute_f1_acc(y_true, y_score, threshold=threshold)
    out["eer"] = compute_eer(y_true, y_score)
    out["auc"] = compute_auc(y_true, y_score)
    out["threshold_eer"] = compute_eer_threshold(y_true, y_score)
    out["threshold"] = float(threshold)
    out["num_samples"] = int(len(y_true))
    return out


def compute_group_metrics(df: pd.DataFrame, group_cols: Sequence[str] = DEFAULT_GROUP_COLS, threshold: float = 0.5):
    rows = []
    for col in group_cols:
        if col not in df.columns:
            continue
        for value, g in df.groupby(col, dropna=False):
            labels = g["label"].astype(int).to_numpy()
            scores = g["prob_spoof"].astype(float).to_numpy()
            reason = "ok"
            if len(np.unique(labels)) < 2:
                eer = float("nan")
                auc = float("nan")
                reason = "single_class_group"
            else:
                eer = compute_eer(labels, scores)
                auc = compute_auc(labels, scores)
            fa = compute_f1_acc(labels, scores, threshold=threshold)
            rows.append({
                "group_by": col,
                "group": "<missing>" if pd.isna(value) else str(value),
                "n": int(len(g)),
                "eer": eer,
                "auc": auc,
                "f1": fa["f1"],
                "acc": fa["acc"],
                "accuracy": fa["accuracy"],
                "reason": reason,
            })
    out = pd.DataFrame(rows)
    if out.empty:
        return out, float("nan")
    valid = out["eer"].dropna()
    worst = float(valid.max()) if len(valid) else float("nan")
    return out, worst


def group_metrics_to_summary(group_df: pd.DataFrame, group_cols: Sequence[str] = DEFAULT_GROUP_COLS) -> dict:
    summary = {col: {} for col in group_cols}
    if group_df.empty:
        return summary
    for row in group_df.to_dict(orient="records"):
        col = str(row["group_by"])
        group = str(row["group"])
        summary.setdefault(col, {})[group] = {
            "n": int(row["n"]),
            "eer": _json_number(row["eer"]),
            "auc": _json_number(row["auc"]),
            "f1": _json_number(row["f1"]),
            "acc": _json_number(row["acc"]),
            "accuracy": _json_number(row.get("accuracy", row["acc"])),
            "reason": str(row["reason"]),
        }
    return summary
