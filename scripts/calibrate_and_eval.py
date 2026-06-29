#!/usr/bin/env python3
"""Calibrate thresholds and recompute metrics from eval predictions.

Supports two threshold strategies:
- global: one threshold learned from all dev data, applied to all eval rows.
- per_domain: each row uses the threshold learned from its own domain in dev.
  If an eval domain is unseen in dev, falls back to global threshold with a warning.
"""
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score


def find_best_threshold(labels, scores, metric="f1", n_steps=200):
    from sklearn.metrics import f1_score, balanced_accuracy_score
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
    return best_t, best_v


def calibrate_eval(dev_csv, eval_csvs, out_dir, metric="f1"):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    # Load dev predictions
    dev_df = pd.read_csv(dev_csv)
    dev_labels = dev_df["label"].astype(int).tolist()
    dev_scores = dev_df["prob_spoof"].astype(float).tolist()

    # Global threshold
    g_t, g_v = find_best_threshold(dev_labels, dev_scores, metric=metric)
    global_info = {"threshold": g_t, "metric": metric, "dev_value": g_v}
    with open(out / "threshold_global.json", "w") as f:
        json.dump(global_info, f, indent=2)

    # Per-domain thresholds
    domain_thresholds = {}
    for dom, g in dev_df.groupby("domain", dropna=False):
        dname = str(dom) if not pd.isna(dom) else "<missing>"
        t, v = find_best_threshold(
            g["label"].astype(int).tolist(),
            g["prob_spoof"].astype(float).tolist(),
            metric=metric,
        )
        domain_thresholds[dname] = {"threshold": t, "dev_value": v, "n": len(g)}
    with open(out / "threshold_by_domain.json", "w") as f:
        json.dump(domain_thresholds, f, indent=2)

    # Recompute metrics on eval sets
    rows = []
    application_report = {}

    for eval_name, eval_csv in eval_csvs.items():
        df = pd.read_csv(eval_csv)
        labels = df["label"].astype(int).tolist()
        scores = df["prob_spoof"].astype(float).tolist()

        # --- Global threshold: apply same threshold to all rows ---
        pred_global = [int(s >= g_t) for s in scores]
        acc_global = accuracy_score(labels, pred_global)
        f1_global = f1_score(labels, pred_global, zero_division=0)
        rows.append({
            "eval_set": eval_name,
            "threshold_source": "global",
            "threshold": g_t,
            "accuracy": acc_global,
            "f1": f1_global,
            "n": len(labels),
        })

        # --- Per-domain threshold: apply domain-specific threshold per row ---
        domains = df["domain"].astype(str).tolist()
        dev_domains = set(domain_thresholds.keys())
        eval_domains = set(domains)
        unknown_domains = eval_domains - dev_domains
        fallback_count = 0

        pred_per_domain = []
        for s, d in zip(scores, domains):
            if d in domain_thresholds:
                t = domain_thresholds[d]["threshold"]
            else:
                t = g_t  # fallback to global
                fallback_count += 1
            pred_per_domain.append(int(s >= t))

        acc_per_domain = accuracy_score(labels, pred_per_domain)
        f1_per_domain = f1_score(labels, pred_per_domain, zero_division=0)
        rows.append({
            "eval_set": eval_name,
            "threshold_source": "per_domain",
            "threshold": "per_row",
            "accuracy": acc_per_domain,
            "f1": f1_per_domain,
            "n": len(labels),
        })

        # Application report for this eval set
        app_info = {
            "n_total": len(labels),
            "n_fallback_to_global": fallback_count,
            "unknown_domains": sorted(unknown_domains) if unknown_domains else [],
            "domain_thresholds_used": {},
        }
        for d in sorted(eval_domains):
            if d in domain_thresholds:
                app_info["domain_thresholds_used"][d] = {
                    "threshold": domain_thresholds[d]["threshold"],
                    "source": "dev",
                    "n_in_eval": domains.count(d),
                }
            else:
                app_info["domain_thresholds_used"][d] = {
                    "threshold": g_t,
                    "source": "global_fallback",
                    "n_in_eval": domains.count(d),
                }
                warnings.warn(
                    f"Domain '{d}' in eval set '{eval_name}' not found in dev set. "
                    f"Using global threshold {g_t:.4f} as fallback."
                )
        application_report[eval_name] = app_info

    cal_df = pd.DataFrame(rows)
    cal_df.to_csv(out / "calibrated_metrics.csv", index=False)

    # Write threshold application report
    with open(out / "threshold_application_report.json", "w") as f:
        json.dump(application_report, f, indent=2)

    print(f"Calibration complete. Results in {out}")
    return cal_df


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev-predictions", required=True)
    ap.add_argument("--eval-predictions", nargs="+", required=True, help="name:path pairs")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--metric", default="f1", choices=["f1", "balanced_accuracy", "accuracy"])
    args = ap.parse_args()
    eval_csvs = {}
    for item in args.eval_predictions:
        name, path = item.split(":", 1)
        eval_csvs[name] = path
    calibrate_eval(args.dev_predictions, eval_csvs, args.out_dir, metric=args.metric)
