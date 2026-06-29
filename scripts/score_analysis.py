#!/usr/bin/env python3
"""Score sanity check and normalization analysis.

Normalization modes:
- eval-derived per-domain z-norm: fits mean/std on eval data itself.
  This is a *transductive diagnostic* — it shows how much domain shift
  affects score distributions, but it is NOT deployable because production
  scores cannot be normalized with future eval statistics.

- dev-fitted per-domain z-norm: fits mean/std on dev predictions, applies
  to eval. This is closer to a deployable strategy (assumes dev domain
  statistics are available at inference time).  Unknown domains fall back
  to dev-global stats — never to eval stats.
"""
import json
import sys
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


def score_sanity(predictions_csv):
    df = pd.read_csv(predictions_csv)
    labels = df["label"].astype(int).to_numpy()
    scores = df["prob_spoof"].astype(float).to_numpy()
    result = {"file": str(predictions_csv), "n": len(df)}

    if len(np.unique(labels)) >= 2:
        auc = float(roc_auc_score(labels, scores))
        result["auc"] = auc
        result["inverted"] = auc < 0.5
        result["effective_auc"] = max(auc, 1 - auc)
    else:
        result["auc"] = None

    # Per-label stats
    for lbl, name in [(0, "bonafide"), (1, "spoof")]:
        sub = scores[labels == lbl]
        result[f"{name}_mean"] = float(sub.mean()) if len(sub) > 0 else None
        result[f"{name}_std"] = float(sub.std()) if len(sub) > 0 else None

    # Per-domain
    domain_stats = {}
    for dom, g in df.groupby("domain", dropna=False):
        dname = str(dom) if not pd.isna(dom) else "<missing>"
        dl = g["label"].astype(int).to_numpy()
        ds = g["prob_spoof"].astype(float).to_numpy()
        stat = {"n": len(g), "score_mean": float(ds.mean()), "score_std": float(ds.std())}
        if len(np.unique(dl)) >= 2:
            stat["auc"] = float(roc_auc_score(dl, ds))
        domain_stats[dname] = stat
    result["per_domain"] = domain_stats
    return result


def z_normalize_global(scores):
    s = np.asarray(scores, dtype=float)
    mu, sigma = s.mean(), s.std()
    if sigma < 1e-8:
        return np.zeros_like(s)
    return (s - mu) / sigma


def z_normalize_per_domain(scores, domains):
    """Eval-derived per-domain z-norm (transductive diagnostic)."""
    s = np.asarray(scores, dtype=float)
    d = np.asarray(domains)
    out = np.zeros_like(s)
    for dom in np.unique(d):
        mask = d == dom
        sub = s[mask]
        mu, sigma = sub.mean(), sub.std()
        out[mask] = 0.0 if sigma < 1e-8 else (sub - mu) / sigma
    return out


def fit_domain_stats(
    scores, domains
) -> Tuple[Dict[str, Dict[str, float]], Dict[str, float]]:
    """Compute per-domain and global mean/std from a reference set (e.g. dev).

    Returns:
        (per_domain_stats, global_stats) where global_stats is the
        mean/std computed over ALL scores in the reference set and can
        be used as a fallback for unseen domains.
    """
    s = np.asarray(scores, dtype=float)
    d = np.asarray(domains)
    stats: Dict[str, Dict[str, float]] = {}
    for dom in np.unique(d):
        mask = d == dom
        sub = s[mask]
        stats[str(dom)] = {"mean": float(sub.mean()), "std": float(sub.std())}
    global_stats: Dict[str, float] = {"mean": float(s.mean()), "std": float(s.std())}
    return stats, global_stats


def apply_domain_stats(
    scores,
    domains,
    domain_stats,
    dev_global_stats: Optional[Dict[str, float]] = None,
):
    """Apply pre-computed domain stats to scores (dev-fitted normalization).

    For domains not present in ``domain_stats``, the function falls back
    to ``dev_global_stats`` (the global mean/std from the **dev** set).
    If ``dev_global_stats`` is ``None`` and an unknown domain is
    encountered, a ``KeyError`` is raised — we explicitly forbid silent
    use of eval-set statistics.
    """
    s = np.asarray(scores, dtype=float)
    d = np.asarray(domains)
    out = np.zeros_like(s)
    for dom in np.unique(d):
        mask = d == dom
        ds = str(dom)
        if ds in domain_stats:
            mu = domain_stats[ds]["mean"]
            sigma = domain_stats[ds]["std"]
        elif dev_global_stats is not None:
            mu = dev_global_stats["mean"]
            sigma = dev_global_stats["std"]
        else:
            raise KeyError(
                f"Domain '{ds}' not in domain_stats and no dev_global_stats "
                f"provided. Refusing to fall back to eval-set statistics."
            )
        out[mask] = 0.0 if sigma < 1e-8 else (s[mask] - mu) / sigma
    return out


def compare_normalization(predictions_csv, dev_predictions_csv=None):
    df = pd.read_csv(predictions_csv)
    labels = df["label"].astype(int).to_numpy()
    scores = df["prob_spoof"].astype(float).to_numpy()
    domains = df["domain"].astype(str).to_numpy()

    results = {}
    if len(np.unique(labels)) >= 2:
        results["raw_auc"] = float(roc_auc_score(labels, scores))

        # Global z-norm (eval-derived, diagnostic)
        g_scores = z_normalize_global(scores)
        results["global_znorm_auc"] = float(roc_auc_score(labels, g_scores))

        # Per-domain z-norm (eval-derived, transductive diagnostic)
        d_scores = z_normalize_per_domain(scores, domains)
        results["per_domain_znorm_auc"] = float(roc_auc_score(labels, d_scores))
        results["per_domain_znorm_note"] = (
            "transductive diagnostic — uses eval set's own domain stats, not deployable"
        )

        # Dev-fitted per-domain z-norm (deployable if dev stats available)
        if dev_predictions_csv is not None:
            dev_df = pd.read_csv(dev_predictions_csv)
            dev_scores = dev_df["prob_spoof"].astype(float).to_numpy()
            dev_domains = dev_df["domain"].astype(str).to_numpy()
            dev_domain_stats, dev_global_stats = fit_domain_stats(dev_scores, dev_domains)
            devfit_scores = apply_domain_stats(
                scores, domains, dev_domain_stats, dev_global_stats=dev_global_stats
            )
            results["devfit_domain_znorm_auc"] = float(roc_auc_score(labels, devfit_scores))
            results["devfit_domain_znorm_note"] = (
                "deployable — domain stats fitted on dev, unknown domains use dev-global fallback"
            )
        else:
            results["devfit_domain_znorm_auc"] = None
            results["devfit_domain_znorm_note"] = (
                "skipped — no dev predictions provided"
            )

    return results


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--predictions", nargs="+", required=True)
    ap.add_argument("--dev-predictions", default=None,
                     help="Optional dev predictions CSV for dev-fitted normalization")
    ap.add_argument("--out-csv", required=True)
    args = ap.parse_args()

    rows = []
    for pred_path in args.predictions:
        sanity = score_sanity(pred_path)
        norm = compare_normalization(pred_path, dev_predictions_csv=args.dev_predictions)
        rows.append({**sanity, **norm})

    out_df = pd.DataFrame(rows)
    Path(args.out_csv).parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(args.out_csv, index=False)
    print(f"Score summary: {args.out_csv}")
    print(out_df.to_string(index=False))
