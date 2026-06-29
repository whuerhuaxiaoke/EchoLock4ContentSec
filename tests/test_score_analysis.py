"""Tests for scripts/score_analysis.py normalization logic."""
import numpy as np
import pandas as pd
import pytest


class TestFitDomainStats:
    def test_returns_per_domain_and_global(self):
        from scripts.score_analysis import fit_domain_stats
        scores = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
        domains = np.array(["a", "a", "a", "b", "b", "b"])
        per_dom, global_stats = fit_domain_stats(scores, domains)
        assert "a" in per_dom
        assert "b" in per_dom
        assert "mean" in global_stats
        assert "std" in global_stats
        np.testing.assert_allclose(global_stats["mean"], 3.5)
        np.testing.assert_allclose(per_dom["a"]["mean"], 2.0)
        np.testing.assert_allclose(per_dom["b"]["mean"], 5.0)

    def test_single_domain(self):
        from scripts.score_analysis import fit_domain_stats
        scores = np.array([10.0, 20.0, 30.0])
        domains = np.array(["x", "x", "x"])
        per_dom, global_stats = fit_domain_stats(scores, domains)
        assert len(per_dom) == 1
        np.testing.assert_allclose(global_stats["mean"], 20.0)


class TestApplyDomainStats:
    def test_known_domain_uses_domain_stats(self):
        """Known domain should use its own domain stats, not global."""
        from scripts.score_analysis import apply_domain_stats
        scores = np.array([10.0, 20.0, 30.0, 40.0])
        domains = np.array(["a", "a", "b", "b"])
        domain_stats = {
            "a": {"mean": 10.0, "std": 5.0},
            "b": {"mean": 40.0, "std": 5.0},
        }
        dev_global = {"mean": 25.0, "std": 10.0}
        result = apply_domain_stats(scores, domains, domain_stats, dev_global_stats=dev_global)
        # a: (10-10)/5=0, (20-10)/5=2
        np.testing.assert_allclose(result[0], 0.0)
        np.testing.assert_allclose(result[1], 2.0)
        # b: (30-40)/5=-2, (40-40)/5=0
        np.testing.assert_allclose(result[2], -2.0)
        np.testing.assert_allclose(result[3], 0.0)

    def test_unknown_domain_fallback_uses_dev_global(self):
        """Unknown domain must fall back to dev global stats, not eval stats."""
        from scripts.score_analysis import apply_domain_stats
        scores = np.array([100.0, 200.0, 300.0, 400.0])
        domains = np.array(["known", "known", "unknown", "unknown"])
        domain_stats = {"known": {"mean": 100.0, "std": 50.0}}
        dev_global = {"mean": 50.0, "std": 10.0}
        result = apply_domain_stats(scores, domains, domain_stats, dev_global_stats=dev_global)
        # known: (100-100)/50=0, (200-100)/50=2
        np.testing.assert_allclose(result[0], 0.0)
        np.testing.assert_allclose(result[1], 2.0)
        # unknown uses dev global (mean=50, std=10): (300-50)/10=25, (400-50)/10=35
        np.testing.assert_allclose(result[2], 25.0)
        np.testing.assert_allclose(result[3], 35.0)

    def test_unknown_domain_no_dev_global_raises(self):
        """Without dev_global_stats, unknown domain must raise KeyError."""
        from scripts.score_analysis import apply_domain_stats
        scores = np.array([10.0, 20.0])
        domains = np.array(["unknown", "unknown"])
        domain_stats = {}  # empty — nothing matches
        with pytest.raises(KeyError, match="no dev_global_stats"):
            apply_domain_stats(scores, domains, domain_stats, dev_global_stats=None)

    def test_unknown_domain_must_not_use_eval_stats(self):
        """Regression: unknown domain fallback must NOT use eval-set mean/std.

        We construct a scenario where dev-global and eval-global differ
        significantly, then verify the result matches dev-global, not eval.
        """
        from scripts.score_analysis import apply_domain_stats
        # Eval scores are centered around 100
        eval_scores = np.array([90.0, 100.0, 110.0, 120.0])
        eval_domains = np.array(["new", "new", "new", "new"])
        domain_stats = {}  # no known domains
        dev_global = {"mean": 0.0, "std": 1.0}  # dev centered around 0
        result = apply_domain_stats(eval_scores, eval_domains, domain_stats, dev_global_stats=dev_global)
        # If it used eval stats (mean=105, std=~11.2), result would be ~[-1.34, -0.45, 0.45, 1.34]
        # If it uses dev stats (mean=0, std=1), result should be [90, 100, 110, 120]
        np.testing.assert_allclose(result, eval_scores)
        # Verify it does NOT match what eval-based normalization would give
        eval_mean, eval_std = eval_scores.mean(), eval_scores.std()
        eval_based = (eval_scores - eval_mean) / eval_std
        assert not np.allclose(result, eval_based), \
            "Result matches eval stats — this is the forbidden transductive fallback!"

    def test_zero_std_domain(self):
        """Domain with zero std should produce zeros, not NaN."""
        from scripts.score_analysis import apply_domain_stats
        scores = np.array([5.0, 5.0])
        domains = np.array(["a", "a"])
        domain_stats = {"a": {"mean": 5.0, "std": 0.0}}
        result = apply_domain_stats(scores, domains, domain_stats, dev_global_stats={"mean": 0.0, "std": 1.0})
        np.testing.assert_allclose(result, [0.0, 0.0])


class TestCompareNormalization:
    def test_with_dev_predictions(self, tmp_path):
        from scripts.score_analysis import compare_normalization
        # Create eval CSV
        eval_df = pd.DataFrame({
            "label": [0, 0, 1, 1],
            "prob_spoof": [0.1, 0.2, 0.8, 0.9],
            "domain": ["a", "a", "b", "b"],
        })
        eval_csv = tmp_path / "eval.csv"
        eval_df.to_csv(eval_csv, index=False)
        # Create dev CSV
        dev_df = pd.DataFrame({
            "label": [0, 0, 1, 1],
            "prob_spoof": [0.15, 0.25, 0.75, 0.85],
            "domain": ["a", "a", "b", "b"],
        })
        dev_csv = tmp_path / "dev.csv"
        dev_df.to_csv(dev_csv, index=False)
        result = compare_normalization(str(eval_csv), dev_predictions_csv=str(dev_csv))
        assert result["devfit_domain_znorm_auc"] is not None
        assert "dev-global fallback" in result["devfit_domain_znorm_note"]

    def test_without_dev_predictions(self, tmp_path):
        from scripts.score_analysis import compare_normalization
        eval_df = pd.DataFrame({
            "label": [0, 0, 1, 1],
            "prob_spoof": [0.1, 0.2, 0.8, 0.9],
            "domain": ["a", "a", "b", "b"],
        })
        eval_csv = tmp_path / "eval.csv"
        eval_df.to_csv(eval_csv, index=False)
        result = compare_normalization(str(eval_csv))
        assert result["devfit_domain_znorm_auc"] is None
        assert "skipped" in result["devfit_domain_znorm_note"]
