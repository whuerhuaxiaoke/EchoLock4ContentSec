"""Group metrics, error analysis, and score distribution utilities."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd


def summarize_groups(predictions_csv: str | Path, group_cols: List[str] = None) -> Dict[str, pd.DataFrame]:
    """Compute per-group summary from predictions.csv."""
    if group_cols is None:
        group_cols = ["domain", "attack", "codec", "language", "replay"]
    df = pd.read_csv(predictions_csv)
    results = {}
    for col in group_cols:
        if col not in df.columns:
            continue
        rows = []
        for val, g in df.groupby(col, dropna=False):
            labels = g["label"].astype(int).to_numpy()
            scores = g["prob_spoof"].astype(float).to_numpy()
            pred = g["pred"].astype(int).to_numpy()
            n = len(g)
            n_bonafide = int((labels == 0).sum())
            n_spoof = int((labels == 1).sum())
            acc = float((pred == labels).mean()) if n > 0 else float("nan")
            fa_rate = float(((pred == 1) & (labels == 0)).sum() / max(1, n_bonafide))
            miss_rate = float(((pred == 0) & (labels == 1)).sum() / max(1, n_spoof))
            rows.append({
                "group": str(val) if not pd.isna(val) else "<missing>",
                "n": n,
                "n_bonafide": n_bonafide,
                "n_spoof": n_spoof,
                "accuracy": acc,
                "fa_rate": fa_rate,
                "miss_rate": miss_rate,
            })
        results[col] = pd.DataFrame(rows)
    return results


def extract_error_examples(predictions_csv: str | Path, n: int = 20) -> pd.DataFrame:
    """Extract false positive and false negative examples."""
    df = pd.read_csv(predictions_csv)
    fp = df[(df["pred"] == 1) & (df["label"] == 0)].head(n // 2)
    fn = df[(df["pred"] == 0) & (df["label"] == 1)].head(n // 2)
    fp = fp.assign(error_type="false_positive")
    fn = fn.assign(error_type="false_negative")
    return pd.concat([fp, fn], ignore_index=True)


def score_distribution_summary(predictions_csv: str | Path) -> Dict[str, Any]:
    """Compute score distribution statistics."""
    df = pd.read_csv(predictions_csv)
    scores = df["prob_spoof"].astype(float)
    labels = df["label"].astype(int)
    bonafide_scores = scores[labels == 0]
    spoof_scores = scores[labels == 1]
    return {
        "overall": {
            "mean": float(scores.mean()),
            "std": float(scores.std()),
            "min": float(scores.min()),
            "max": float(scores.max()),
            "median": float(scores.median()),
        },
        "bonafide": {
            "mean": float(bonafide_scores.mean()) if len(bonafide_scores) > 0 else None,
            "std": float(bonafide_scores.std()) if len(bonafide_scores) > 0 else None,
            "n": int(len(bonafide_scores)),
        },
        "spoof": {
            "mean": float(spoof_scores.mean()) if len(spoof_scores) > 0 else None,
            "std": float(spoof_scores.std()) if len(spoof_scores) > 0 else None,
            "n": int(len(spoof_scores)),
        },
        "separation": float(spoof_scores.mean() - bonafide_scores.mean()) if len(bonafide_scores) > 0 and len(spoof_scores) > 0 else None,
    }


# --- Threshold calibration ---

def find_best_threshold(
    labels: list[int],
    scores: list[float],
    metric: str = "f1",
    n_steps: int = 200,
) -> dict:
    """Find the threshold that maximizes the given metric on dev set."""
    import numpy as np
    from sklearn.metrics import f1_score, balanced_accuracy_score, accuracy_score
    labels = np.asarray(labels).astype(int)
    scores = np.asarray(scores).astype(float)
    thresholds = np.linspace(0.0, 1.0, n_steps + 1)
    best_t, best_v = 0.5, -1.0
    for t in thresholds:
        pred = (scores >= t).astype(int)
        if metric == "f1":
            v = f1_score(labels, pred, zero_division=0)
        elif metric == "balanced_accuracy":
            v = balanced_accuracy_score(labels, pred)
        else:
            v = accuracy_score(labels, pred)
        if v > best_v:
            best_v = v
            best_t = float(t)
    return {"threshold": best_t, "metric": metric, "value": float(best_v)}


def apply_threshold(scores: list[float], threshold: float) -> list[int]:
    """Apply a fixed threshold to get binary predictions."""
    return [int(s >= threshold) for s in scores]


def per_domain_thresholds(
    predictions_csv: str | Path,
    metric: str = "f1",
) -> dict:
    """Find optimal threshold per domain from predictions CSV."""
    df = pd.read_csv(str(predictions_csv))
    results = {}
    for domain, g in df.groupby("domain", dropna=False):
        dname = str(domain) if not pd.isna(domain) else "<missing>"
        res = find_best_threshold(
            g["label"].astype(int).tolist(),
            g["prob_spoof"].astype(float).tolist(),
            metric=metric,
        )
        res["n"] = len(g)
        results[dname] = res
    return results


# --- Score normalization ---

def score_normalize_global(scores: list[float]) -> list[float]:
    """Global z-score normalization."""
    import numpy as np
    s = np.asarray(scores, dtype=float)
    mu, sigma = s.mean(), s.std()
    if sigma < 1e-8:
        return [0.0] * len(scores)
    return ((s - mu) / sigma).tolist()


def score_normalize_per_domain(
    scores: list[float],
    domains: list[str],
) -> list[float]:
    """Per-domain z-score normalization."""
    import numpy as np
    s = np.asarray(scores, dtype=float)
    d = np.asarray(domains)
    out = np.zeros_like(s)
    for dom in np.unique(d):
        mask = d == dom
        subset = s[mask]
        mu, sigma = subset.mean(), subset.std()
        if sigma < 1e-8:
            out[mask] = 0.0
        else:
            out[mask] = (subset - mu) / sigma
    return out.tolist()


def score_sanity_check(predictions_csv: str | Path) -> dict:
    """Full score sanity check: AUC, polarity, per-domain stats."""
    from sklearn.metrics import roc_auc_score
    df = pd.read_csv(str(predictions_csv))
    labels = df["label"].astype(int).to_numpy()
    scores = df["prob_spoof"].astype(float).to_numpy()
    result = {"n": len(df)}
    if len(np.unique(labels)) >= 2:
        auc = float(roc_auc_score(labels, scores))
        result["auc"] = auc
        result["inverted"] = auc < 0.5
        result["effective_auc"] = max(auc, 1 - auc)
    else:
        result["auc"] = None
        result["inverted"] = None
    # Per-domain
    domain_stats = {}
    for dom, g in df.groupby("domain", dropna=False):
        dname = str(dom) if not pd.isna(dom) else "<missing>"
        dl = g["label"].astype(int).to_numpy()
        ds = g["prob_spoof"].astype(float).to_numpy()
        stat = {
            "n": len(g),
            "score_mean": float(ds.mean()),
            "score_std": float(ds.std()),
        }
        if len(np.unique(dl)) >= 2:
            stat["auc"] = float(roc_auc_score(dl, ds))
        domain_stats[dname] = stat
    result["per_domain"] = domain_stats
    # Per-label
    for lbl in [0, 1]:
        sub = scores[labels == lbl]
        lbl_name = "bonafide" if lbl == 0 else "spoof"
        result[f"{lbl_name}_mean"] = float(sub.mean()) if len(sub) > 0 else None
        result[f"{lbl_name}_std"] = float(sub.std()) if len(sub) > 0 else None
    return result

# --- Attack source classification ---

# CVoiceFake attack names (vocoder-based)
_CVOICEFAKE_ATTACKS = {
    "griffin_lim", "world", "parallel_wavegan", "style_melgan",
    "multiband_melgan", "waveglow", "wavernn", "lpcnet",
}


def classify_attack_source(domain: str, attack: str) -> str:
    """Classify whether an attack belongs to CVoiceFake or ASVspoof."""
    d = str(domain).lower()
    a = str(attack).lower()

    if "cvoicefake" in d:
        return "cvoicefake"
    if "asvspoof" in d:
        return "asvspoof"
    if a in _CVOICEFAKE_ATTACKS:
        return "cvoicefake"
    if a.startswith("a") and a[1:].isdigit():
        return "asvspoof"
    if a == "none":
        return "bonafide"
    return "unknown"
