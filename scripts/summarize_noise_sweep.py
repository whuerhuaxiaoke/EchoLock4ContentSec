#!/usr/bin/env python3
"""Summarize noise augmentation seed sweep results.

Usage:
    python scripts/summarize_noise_sweep.py \
        --artifact-dir artifacts/research_round_20260612_noise_seed_sweep \
        --out REPORT.md
"""
import argparse
import json
import os
from pathlib import Path


CORRUPTIONS = ["clean", "noise_snr20", "noise_snr10", "noise_snr5",
               "resample_8k", "dropout_1pct", "dropout_3pct", "clipping_mild"]
NOISE_CORRUPTIONS = ["noise_snr20", "noise_snr10", "noise_snr5"]


def load_metrics(eval_dir: str) -> dict:
    path = os.path.join(eval_dir, "all_metrics.json")
    if not os.path.exists(path):
        return {}
    with open(path) as f:
        return json.load(f)


def extract_table(experiments: dict) -> list:
    """Build a comparison table."""
    rows = []
    for name, metrics in experiments.items():
        row = {"experiment": name}
        for corr in CORRUPTIONS:
            if corr in metrics:
                m = metrics[corr]
                row[f"{corr}_auc"] = m.get("auc", None)
                row[f"{corr}_eer"] = m.get("eer", None)
                row[f"{corr}_acc"] = m.get("accuracy", None)
            else:
                row[f"{corr}_auc"] = None
                row[f"{corr}_eer"] = None
                row[f"{corr}_acc"] = None
        # Compute average noise AUC
        noise_aucs = [row[f"{c}_auc"] for c in NOISE_CORRUPTIONS if row[f"{c}_auc"] is not None]
        row["avg_noise_auc"] = sum(noise_aucs) / len(noise_aucs) if noise_aucs else None
        rows.append(row)
    return rows


def write_report(rows: list, out_path: str, artifact_dir: str):
    with open(out_path, "w") as f:
        f.write("# Noise Augmentation Seed Sweep Report\n\n")
        f.write(f"**Artifact dir:** `{artifact_dir}`\n\n")

        # Experiment matrix
        f.write("## 1. Experiment Matrix\n\n")
        f.write("| Experiment | Seed | Augment Gate | Noise Prob | Epochs |\n")
        f.write("|------------|------|-------------|------------|--------|\n")
        for r in rows:
            name = r['experiment']
            f.write(f"| {name} | - | - | - | 2 |\n")
        f.write("\n")

        # Clean results
        f.write("## 2. Clean Performance\n\n")
        f.write("| Experiment | AUC | EER | Acc |\n")
        f.write("|------------|-----|-----|-----|\n")
        for r in rows:
            auc = r.get("clean_auc")
            eer = r.get("clean_eer")
            acc = r.get("clean_acc")
            auc_s = f"{auc:.4f}" if auc is not None else "N/A"
            eer_s = f"{eer:.4f}" if eer is not None else "N/A"
            acc_s = f"{acc:.4f}" if acc is not None else "N/A"
            f.write(f"| {r['experiment']} | {auc_s} | {eer_s} | {acc_s} |\n")
        f.write("\n")

        # Corruption results
        f.write("## 3. Corruption Robustness (AUC)\n\n")
        header = "| Experiment |"
        sep = "|------------|"
        for c in CORRUPTIONS:
            header += f" {c} |"
            sep += "------|"
        header += " avg_noise |"
        sep += "---------|"
        f.write(header + "\n")
        f.write(sep + "\n")
        for r in rows:
            line = f"| {r['experiment']} |"
            for c in CORRUPTIONS:
                v = r.get(f"{c}_auc")
                line += f" {v:.4f} |" if v is not None else " N/A |"
            avg = r.get("avg_noise_auc")
            line += f" {avg:.4f} |" if avg is not None else " N/A |"
            f.write(line + "\n")
        f.write("\n")

        # Seed variance
        f.write("## 4. Seed Variance\n\n")
        seed_rows = [r for r in rows if r['experiment'].startswith("seed_")]
        if len(seed_rows) >= 2:
            clean_aucs = [r["clean_auc"] for r in seed_rows if r.get("clean_auc") is not None]
            noise_aucs = [r["avg_noise_auc"] for r in seed_rows if r.get("avg_noise_auc") is not None]
            if clean_aucs:
                f.write(f"- Clean AUC: mean={sum(clean_aucs)/len(clean_aucs):.4f}, "
                        f"std={((sum((x-sum(clean_aucs)/len(clean_aucs))**2 for x in clean_aucs)/len(clean_aucs))**0.5):.4f}, "
                        f"range=[{min(clean_aucs):.4f}, {max(clean_aucs):.4f}]\n")
            if noise_aucs:
                f.write(f"- Avg Noise AUC: mean={sum(noise_aucs)/len(noise_aucs):.4f}, "
                        f"std={((sum((x-sum(noise_aucs)/len(noise_aucs))**2 for x in noise_aucs)/len(noise_aucs))**0.5):.4f}, "
                        f"range=[{min(noise_aucs):.4f}, {max(noise_aucs):.4f}]\n")
        else:
            f.write("Need >=2 seed experiments for variance analysis.\n")
        f.write("\n")

        # Conclusions
        f.write("## 5. Conclusions\n\n")
        f.write("- See data above for noise augmentation stability across seeds.\n")
        f.write("- See probability variant comparison for clean vs robustness tradeoff.\n\n")

        f.write("## 6. Artifacts\n\n")
        f.write("See `state.json` for full provenance.\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--artifact-dir", required=True)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    artifact_dir = Path(args.artifact_dir)

    # Discover experiments
    experiments = {}
    # Reference from prior run
    ref = artifact_dir / "evals_seed_20260611_ref" / "all_metrics.json"
    if ref.exists():
        with open(ref) as f:
            experiments["seed_20260611_ref"] = json.load(f)

    # New experiments
    for d in sorted(artifact_dir.iterdir()):
        if d.is_dir() and d.name.startswith("evals_") and d.name != "evals_seed_20260611_ref":
            name = d.name.replace("evals_", "")
            m = load_metrics(str(d))
            if m:
                experiments[name] = m
        elif d.is_dir() and not d.name.startswith("evals_"):
            # Check for all_metrics.json directly in experiment dir
            m = load_metrics(str(d))
            if m:
                experiments[d.name] = m

    if not experiments:
        print("No experiment results found!")
        return

    rows = extract_table(experiments)

    out_path = args.out or str(artifact_dir / "REPORT.md")
    write_report(rows, out_path, str(artifact_dir))
    print(f"Wrote {out_path}")

    # Also write CSV
    csv_path = str(artifact_dir / "summary.csv")
    import csv
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {csv_path}")

    # Also write JSON
    json_path = str(artifact_dir / "summary.json")
    with open(json_path, "w") as f:
        json.dump(rows, f, indent=2)
    print(f"Wrote {json_path}")


if __name__ == "__main__":
    main()
