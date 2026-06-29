"""Tests for scripts/calibrate_and_eval.py per-domain threshold logic."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


def _make_predictions(path: Path, n=100, domain="test", seed=42):
    """Create a synthetic predictions CSV with known score distributions."""
    rng = np.random.RandomState(seed)
    labels = np.array([0] * (n // 2) + [1] * (n // 2))
    # bonafide scores low, spoof scores high
    scores = np.concatenate([
        rng.uniform(0.0, 0.4, n // 2),
        rng.uniform(0.6, 1.0, n // 2),
    ])
    df = pd.DataFrame({
        "utt_id": [f"utt_{i}" for i in range(n)],
        "path": [f"/fake/{i}.wav" for i in range(n)],
        "label": labels,
        "prob_spoof": scores,
        "pred": (scores >= 0.5).astype(int),
        "attack": ["none"] * (n // 2) + ["A01"] * (n // 2),
        "domain": [domain] * n,
        "language": ["en"] * n,
        "codec": ["wav"] * n,
        "replay": ["none"] * n,
    })
    df.to_csv(path, index=False)
    return df


class TestCalibrateEval:
    def test_global_threshold_applied_uniformly(self, tmp_path):
        """Global threshold should apply the same threshold to all rows."""
        from scripts.calibrate_and_eval import calibrate_eval

        dev_path = tmp_path / "dev.csv"
        _make_predictions(dev_path, n=200, domain="cv", seed=42)

        eval_path = tmp_path / "eval.csv"
        _make_predictions(eval_path, n=100, domain="cv", seed=99)

        out_dir = tmp_path / "calibration"
        cal_df = calibrate_eval(
            str(dev_path), {"eval": str(eval_path)}, str(out_dir), metric="f1"
        )

        global_row = cal_df[(cal_df["eval_set"] == "eval") & (cal_df["threshold_source"] == "global")]
        assert len(global_row) == 1
        assert global_row.iloc[0]["accuracy"] > 0.5

    def test_per_domain_threshold_per_row(self, tmp_path):
        """Per-domain threshold should apply different thresholds to rows from different domains."""
        from scripts.calibrate_and_eval import calibrate_eval

        # Dev set with two domains having very different score distributions
        rng = np.random.RandomState(42)
        # Domain A: bonafide scores ~0.1, spoof scores ~0.7
        n_per = 100
        labels_a = np.array([0] * (n_per // 2) + [1] * (n_per // 2))
        scores_a = np.concatenate([rng.uniform(0.0, 0.2, n_per // 2), rng.uniform(0.5, 0.9, n_per // 2)])
        # Domain B: bonafide scores ~0.3, spoof scores ~0.9
        labels_b = np.array([0] * (n_per // 2) + [1] * (n_per // 2))
        scores_b = np.concatenate([rng.uniform(0.1, 0.5, n_per // 2), rng.uniform(0.7, 1.0, n_per // 2)])

        dev_df = pd.DataFrame({
            "utt_id": [f"dev_a_{i}" for i in range(n_per)] + [f"dev_b_{i}" for i in range(n_per)],
            "path": [f"/fake/{i}.wav" for i in range(2 * n_per)],
            "label": np.concatenate([labels_a, labels_b]),
            "prob_spoof": np.concatenate([scores_a, scores_b]),
            "pred": np.zeros(2 * n_per, dtype=int),
            "attack": ["none"] * (n_per // 2) + ["A01"] * (n_per // 2) + ["none"] * (n_per // 2) + ["A01"] * (n_per // 2),
            "domain": ["domainA"] * n_per + ["domainB"] * n_per,
            "language": ["en"] * 2 * n_per,
            "codec": ["wav"] * 2 * n_per,
            "replay": ["none"] * 2 * n_per,
        })
        dev_path = tmp_path / "dev.csv"
        dev_df.to_csv(dev_path, index=False)

        # Eval with mixed domains
        eval_df = dev_df.copy()
        eval_path = tmp_path / "eval.csv"
        eval_df.to_csv(eval_path, index=False)

        out_dir = tmp_path / "calibration"
        cal_df = calibrate_eval(
            str(dev_path), {"eval": str(eval_path)}, str(out_dir), metric="f1"
        )

        # Per-domain should differ from global
        global_acc = cal_df[(cal_df["eval_set"] == "eval") & (cal_df["threshold_source"] == "global")]["accuracy"].iloc[0]
        per_domain_acc = cal_df[(cal_df["eval_set"] == "eval") & (cal_df["threshold_source"] == "per_domain")]["accuracy"].iloc[0]
        # Both should be reasonable
        assert global_acc > 0.5
        assert per_domain_acc > 0.5

        # Check threshold application report
        with open(out_dir / "threshold_application_report.json") as f:
            report = json.load(f)
        assert "eval" in report
        assert report["eval"]["n_fallback_to_global"] == 0  # all domains known

    def test_unknown_domain_fallback(self, tmp_path):
        """Unknown domains should fallback to global threshold."""
        from scripts.calibrate_and_eval import calibrate_eval

        # Dev has only domainA
        rng = np.random.RandomState(42)
        n = 100
        dev_df = pd.DataFrame({
            "utt_id": [f"dev_{i}" for i in range(n)],
            "path": [f"/fake/{i}.wav" for i in range(n)],
            "label": np.array([0] * 50 + [1] * 50),
            "prob_spoof": np.concatenate([rng.uniform(0.0, 0.3, 50), rng.uniform(0.7, 1.0, 50)]),
            "pred": np.zeros(n, dtype=int),
            "attack": ["none"] * 50 + ["A01"] * 50,
            "domain": ["domainA"] * n,
            "language": ["en"] * n,
            "codec": ["wav"] * n,
            "replay": ["none"] * n,
        })
        dev_path = tmp_path / "dev.csv"
        dev_df.to_csv(dev_path, index=False)

        # Eval has domainA and domainB (unknown)
        eval_df = dev_df.copy()
        # Add domainB rows
        extra = pd.DataFrame({
            "utt_id": [f"eval_b_{i}" for i in range(50)],
            "path": [f"/fake/b_{i}.wav" for i in range(50)],
            "label": np.array([0] * 25 + [1] * 25),
            "prob_spoof": np.concatenate([rng.uniform(0.0, 0.3, 25), rng.uniform(0.7, 1.0, 25)]),
            "pred": np.zeros(50, dtype=int),
            "attack": ["none"] * 25 + ["B01"] * 25,
            "domain": ["domainB"] * 50,
            "language": ["en"] * 50,
            "codec": ["wav"] * 50,
            "replay": ["none"] * 50,
        })
        eval_full = pd.concat([eval_df, extra], ignore_index=True)
        eval_path = tmp_path / "eval.csv"
        eval_full.to_csv(eval_path, index=False)

        out_dir = tmp_path / "calibration"
        cal_df = calibrate_eval(
            str(dev_path), {"eval": str(eval_path)}, str(out_dir), metric="f1"
        )

        # Check fallback recorded
        with open(out_dir / "threshold_application_report.json") as f:
            report = json.load(f)
        assert report["eval"]["n_fallback_to_global"] == 50
        assert "domainB" in report["eval"]["unknown_domains"]

    def test_per_domain_accuracy_matches_manual(self, tmp_path):
        """Per-domain accuracy should match manual computation."""
        from scripts.calibrate_and_eval import calibrate_eval, find_best_threshold

        rng = np.random.RandomState(42)
        n = 200
        domains = ["d1"] * 100 + ["d2"] * 100
        labels = np.array([0] * 50 + [1] * 50 + [0] * 50 + [1] * 50)
        scores = np.concatenate([
            rng.uniform(0.0, 0.3, 50), rng.uniform(0.7, 1.0, 50),
            rng.uniform(0.1, 0.4, 50), rng.uniform(0.6, 0.9, 50),
        ])

        dev_df = pd.DataFrame({
            "utt_id": [f"dev_{i}" for i in range(n)],
            "path": [f"/fake/{i}.wav" for i in range(n)],
            "label": labels, "prob_spoof": scores, "pred": np.zeros(n, dtype=int),
            "attack": ["none"] * 100 + ["A01"] * 100,
            "domain": domains, "language": ["en"] * n,
            "codec": ["wav"] * n, "replay": ["none"] * n,
        })
        dev_path = tmp_path / "dev.csv"
        dev_df.to_csv(dev_path, index=False)

        # Use same as eval for simplicity
        eval_path = tmp_path / "eval.csv"
        dev_df.to_csv(eval_path, index=False)

        out_dir = tmp_path / "calibration"
        cal_df = calibrate_eval(
            str(dev_path), {"eval": str(eval_path)}, str(out_dir), metric="f1"
        )

        # Manual per-domain accuracy
        with open(out_dir / "threshold_by_domain.json") as f:
            domain_thresholds = json.load(f)

        manual_correct = 0
        for _, row in dev_df.iterrows():
            t = domain_thresholds[row["domain"]]["threshold"]
            pred = int(row["prob_spoof"] >= t)
            manual_correct += int(pred == int(row["label"]))
        manual_acc = manual_correct / len(dev_df)

        per_domain_row = cal_df[(cal_df["eval_set"] == "eval") & (cal_df["threshold_source"] == "per_domain")]
        assert abs(per_domain_row.iloc[0]["accuracy"] - manual_acc) < 1e-6
