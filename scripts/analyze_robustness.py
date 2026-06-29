#!/usr/bin/env python3
"""Analyze robustness eval results and generate summary metrics.

Usage:
    python scripts/analyze_robustness.py \
        --eval-dir artifacts/robustness_20260611_2300/evals \
        --out-dir artifacts/robustness_20260611_2300/analysis
"""

import argparse
import csv
import json
import os
from collections import defaultdict
from pathlib import Path


def load_metrics(eval_dir: str, model: str, corruption: str) -> dict:
    """Load metrics.json for a specific model and corruption."""
    path = os.path.join(eval_dir, model, corruption, "metrics.json")
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return {}


def load_detailed_preds(eval_dir: str, model: str, corruption: str) -> list[dict]:
    """Load detailed predictions if available."""
    path = os.path.join(eval_dir, model, corruption, "predictions.csv")
    if os.path.exists(path):
        with open(path) as f:
            reader = csv.DictReader(f)
            return list(reader)
    return []


def main():
    parser = argparse.ArgumentParser(description="Analyze robustness results")
    parser.add_argument("--eval-dir", required=True, help="Base eval directory")
    parser.add_argument("--out-dir", required=True, help="Output analysis directory")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    eval_dir = Path(args.eval_dir)

    # Discover models and corruptions
    models = ["mamba", "bigru"]
    corruptions = set()
    for model in models:
        model_dir = eval_dir / model
        if model_dir.exists():
            for d in model_dir.iterdir():
                if d.is_dir() and (d / "metrics.json").exists():
                    corruptions.add(d.name)
    corruptions = sorted(corruptions)

    print(f"Models: {models}")
    print(f"Corruptions: {corruptions}")

    # Collect all metrics
    all_metrics = {}
    for model in models:
        for corr in corruptions:
            m = load_metrics(str(eval_dir), model, corr)
            if m:
                all_metrics[f"{model}_{corr}"] = m

    # Build robustness_metrics.csv
    metrics_rows = []
    clean_metrics = {}
    for model in models:
        clean_key = f"{model}_clean"
        if clean_key in all_metrics:
            clean_metrics[model] = all_metrics[clean_key]

    for model in models:
        for corr in corruptions:
            key = f"{model}_{corr}"
            m = all_metrics.get(key, {})
            if not m:
                continue

            row = {
                "model": model,
                "corruption": corr,
                "n": m.get("num_samples", m.get("n_samples", 0)),
                "accuracy": m.get("accuracy", None),
                "auc": m.get("auc", None),
                "eer": m.get("eer", None),
                "f1": m.get("f1", None),
            }

            # Compute deltas vs clean
            if corr != "clean" and model in clean_metrics:
                clean = clean_metrics[model]
                if m.get("auc") and clean.get("auc"):
                    row["auc_drop_vs_clean"] = round(clean["auc"] - m["auc"], 4)
                if m.get("eer") and clean.get("eer"):
                    row["eer_increase_vs_clean"] = round(m["eer"] - clean["eer"], 4)

            metrics_rows.append(row)

    # Write robustness_metrics.csv
    if metrics_rows:
        fieldnames = ["model", "corruption", "n", "accuracy", "auc", "eer", "f1",
                       "auc_drop_vs_clean", "eer_increase_vs_clean"]
        csv_path = os.path.join(args.out_dir, "robustness_metrics.csv")
        with open(csv_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(metrics_rows)
        print(f"Wrote {csv_path}")

    # Build robustness_summary.json
    summary = {
        "models": {},
        "corruption_ranking": [],
        "worst_corruption": None,
        "average_auc_drop": None,
    }

    auc_drops = []
    for model in models:
        model_summary = {"clean": {}, "corruptions": {}}
        clean = clean_metrics.get(model, {})
        model_summary["clean"] = {
            "auc": clean.get("auc"),
            "eer": clean.get("eer"),
            "accuracy": clean.get("accuracy"),
        }

        for corr in corruptions:
            if corr == "clean":
                continue
            key = f"{model}_{corr}"
            m = all_metrics.get(key, {})
            if not m:
                continue
            drop = None
            if m.get("auc") and clean.get("auc"):
                drop = round(clean["auc"] - m["auc"], 4)
                auc_drops.append((model, corr, drop))
            model_summary["corruptions"][corr] = {
                "auc": m.get("auc"),
                "eer": m.get("eer"),
                "accuracy": m.get("accuracy"),
                "auc_drop": drop,
            }

        summary["models"][model] = model_summary

    # Find worst corruption
    if auc_drops:
        auc_drops.sort(key=lambda x: x[2], reverse=True)
        summary["corruption_ranking"] = [
            {"model": m, "corruption": c, "auc_drop": d} for m, c, d in auc_drops
        ]
        summary["worst_corruption"] = {
            "model": auc_drops[0][0],
            "corruption": auc_drops[0][1],
            "auc_drop": auc_drops[0][2],
        }
        summary["average_auc_drop"] = round(sum(d for _, _, d in auc_drops) / len(auc_drops), 4)

    json_path = os.path.join(args.out_dir, "robustness_summary.json")
    with open(json_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Wrote {json_path}")

    # Load group_metrics for hard attack analysis
    def load_group_metrics(eval_dir: str, model: str, corruption: str) -> list[dict]:
        path = os.path.join(eval_dir, model, corruption, "group_metrics.csv")
        if os.path.exists(path):
            with open(path) as f:
                reader = csv.DictReader(f)
                return list(reader)
        return []

    # Build hard attack table from group_metrics
    hard_attacks = {}
    hard_attack_names = ["griffin_lim", "world"]
    for model in models:
        for corr in ["clean"]:
            gm = load_group_metrics(str(eval_dir), model, corr)
            for row in gm:
                if row.get("group_by") == "attack" and row.get("group") in hard_attack_names:
                    key = f"{model}_{row['group']}"
                    hard_attacks[key] = {
                        "model": model,
                        "attack": row["group"],
                        "n": int(row.get("n", 0)),
                        "f1": float(row.get("f1", 0)) if row.get("f1") else None,
                        "acc": float(row.get("acc", row.get("accuracy", 0))) if row.get("acc") or row.get("accuracy") else None,
                    }

    # Write hard_attack_metrics.csv
    if hard_attacks:
        ha_fieldnames = ["model", "attack", "n", "f1", "acc"]
        ha_csv_path = os.path.join(args.out_dir, "hard_attack_metrics.csv")
        with open(ha_csv_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=ha_fieldnames)
            writer.writeheader()
            for v in hard_attacks.values():
                writer.writerow(v)
        print(f"Wrote {ha_csv_path}")

    # Print summary
    print("\n=== Robustness Summary ===")
    for model in models:
        ms = summary["models"].get(model, {})
        clean = ms.get("clean", {})
        print(f"\n{model.upper()}:")
        print(f"  Clean: AUC={clean.get('auc', 'N/A')}, EER={clean.get('eer', 'N/A')}")
        for corr, data in ms.get("corruptions", {}).items():
            drop = data.get("auc_drop", "N/A")
            if isinstance(drop, float):
                drop = f"{drop:+.4f}"
            print(f"  {corr}: AUC={data.get('auc', 'N/A')}, drop={drop}")


if __name__ == "__main__":
    main()
