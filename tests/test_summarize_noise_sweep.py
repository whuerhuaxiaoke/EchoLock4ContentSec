"""Tests for scripts/summarize_noise_sweep.py"""
import json
import os
import tempfile
from pathlib import Path

import pytest


def _make_fake_metrics(tmp_dir: str, name: str, auc_values: dict):
    """Create a fake all_metrics.json for testing."""
    metrics = {}
    for corr, auc in auc_values.items():
        metrics[corr] = {"auc": auc, "eer": 0.2, "accuracy": 0.8}
    d = os.path.join(tmp_dir, f"evals_{name}")
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "all_metrics.json"), "w") as f:
        json.dump(metrics, f)
    return d


def test_extract_table():
    from scripts.summarize_noise_sweep import extract_table
    experiments = {
        "exp_a": {
            "clean": {"auc": 0.9, "eer": 0.1, "accuracy": 0.85},
            "noise_snr20": {"auc": 0.8, "eer": 0.2, "accuracy": 0.75},
            "noise_snr10": {"auc": 0.7, "eer": 0.3, "accuracy": 0.70},
            "noise_snr5": {"auc": 0.6, "eer": 0.4, "accuracy": 0.65},
        }
    }
    rows = extract_table(experiments)
    assert len(rows) == 1
    r = rows[0]
    assert r["experiment"] == "exp_a"
    assert r["clean_auc"] == 0.9
    assert r["avg_noise_auc"] == pytest.approx((0.8 + 0.7 + 0.6) / 3)


def test_extract_table_missing_corruption():
    from scripts.summarize_noise_sweep import extract_table
    experiments = {
        "exp_b": {
            "clean": {"auc": 0.9, "eer": 0.1, "accuracy": 0.85},
        }
    }
    rows = extract_table(experiments)
    r = rows[0]
    assert r["noise_snr20_auc"] is None
    assert r["avg_noise_auc"] is None


def test_write_report(tmp_path):
    from scripts.summarize_noise_sweep import extract_table, write_report
    experiments = {
        "seed_1": {
            "clean": {"auc": 0.88, "eer": 0.15, "accuracy": 0.83},
            "noise_snr20": {"auc": 0.80, "eer": 0.25, "accuracy": 0.75},
            "noise_snr10": {"auc": 0.78, "eer": 0.27, "accuracy": 0.73},
            "noise_snr5": {"auc": 0.75, "eer": 0.30, "accuracy": 0.70},
        },
        "seed_2": {
            "clean": {"auc": 0.87, "eer": 0.16, "accuracy": 0.82},
            "noise_snr20": {"auc": 0.81, "eer": 0.24, "accuracy": 0.76},
            "noise_snr10": {"auc": 0.79, "eer": 0.26, "accuracy": 0.74},
            "noise_snr5": {"auc": 0.76, "eer": 0.29, "accuracy": 0.71},
        },
    }
    rows = extract_table(experiments)
    out_path = str(tmp_path / "REPORT.md")
    write_report(rows, out_path, "/fake/dir")
    content = Path(out_path).read_text()
    assert "seed_1" in content
    assert "seed_2" in content
    assert "Seed Variance" in content
    assert "0.8800" in content


def test_csv_json_output(tmp_path):
    from scripts.summarize_noise_sweep import extract_table
    import csv
    experiments = {
        "exp1": {
            "clean": {"auc": 0.9, "eer": 0.1, "accuracy": 0.85},
            "noise_snr20": {"auc": 0.8, "eer": 0.2, "accuracy": 0.75},
            "noise_snr10": {"auc": 0.7, "eer": 0.3, "accuracy": 0.70},
            "noise_snr5": {"auc": 0.6, "eer": 0.4, "accuracy": 0.65},
        }
    }
    rows = extract_table(experiments)

    # CSV
    csv_path = str(tmp_path / "summary.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    with open(csv_path) as f:
        reader = csv.DictReader(f)
        csv_rows = list(reader)
    assert len(csv_rows) == 1
    assert csv_rows[0]["experiment"] == "exp1"

    # JSON
    json_path = str(tmp_path / "summary.json")
    with open(json_path, "w") as f:
        json.dump(rows, f, indent=2)
    with open(json_path) as f:
        json_rows = json.load(f)
    assert len(json_rows) == 1
    assert json_rows[0]["experiment"] == "exp1"
