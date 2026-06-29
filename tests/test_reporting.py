"""Tests for echolock.experiments.reporting module."""
import json
from pathlib import Path

import pytest


class TestAucSanityCheck:
    def test_normal_auc(self):
        from echolock.experiments.reporting import auc_sanity_check
        assert auc_sanity_check(0.95) == ""
        assert auc_sanity_check(0.5) == ""

    def test_low_auc_warning(self):
        from echolock.experiments.reporting import auc_sanity_check
        result = auc_sanity_check(0.40)
        assert "WARNING" in result
        assert "0.40" in result
        assert "0.60" in result  # effective AUC = 1 - 0.40

    def test_nan_auc(self):
        from echolock.experiments.reporting import auc_sanity_check
        import math
        assert auc_sanity_check(float("nan")) == ""


class TestBuildExperimentTable:
    def test_basic_table(self):
        from echolock.experiments.reporting import build_experiment_table
        experiments = [
            {"name": "test1", "metrics": {"accuracy": 0.9, "f1": 0.85, "eer": 0.1, "auc": 0.95, "num_samples": 100}},
            {"name": "test2", "metrics": {"accuracy": 0.8, "f1": 0.75, "eer": 0.2, "auc": 0.85, "num_samples": 200}},
        ]
        table = build_experiment_table(experiments)
        assert "test1" in table
        assert "test2" in table
        assert "0.9000" in table
        assert "---" in table

    def test_empty_experiments(self):
        from echolock.experiments.reporting import build_experiment_table
        table = build_experiment_table([])
        assert "No experiments" in table

    def test_auc_warning_in_notes(self):
        from echolock.experiments.reporting import build_experiment_table
        experiments = [
            {"name": "cross_domain", "metrics": {"accuracy": 0.5, "f1": 0.3, "eer": 0.5, "auc": 0.40, "num_samples": 100}},
        ]
        table = build_experiment_table(experiments)
        assert "WARNING" in table


class TestFormatNumber:
    def test_float(self):
        from echolock.experiments.reporting import format_number
        assert format_number(0.1234567) == "0.1235"
        assert format_number(0.1, digits=2) == "0.10"

    def test_none(self):
        from echolock.experiments.reporting import format_number
        assert format_number(None) == "N/A"

    def test_nan(self):
        from echolock.experiments.reporting import format_number
        import math
        assert format_number(float("nan")) == "N/A"


class TestGenerateStructuredSummary:
    def test_creates_file(self, tmp_path):
        from echolock.experiments.reporting import generate_structured_summary
        gen_dir = tmp_path / "generalization_test"
        gen_dir.mkdir()
        state = {
            "status": "complete",
            "git_commit_start": "abc1234",
            "experiments": [
                {"name": "cvoice_mamba", "metrics": {"accuracy": 0.89, "f1": 0.88, "eer": 0.12, "auc": 0.95, "num_samples": 1600}},
                {"name": "cross_cvoice_on_asvspoof", "metrics": {"accuracy": 0.50, "eer": 0.57, "auc": 0.40, "num_samples": 600}},
            ],
        }
        with open(gen_dir / "state.json", "w") as f:
            json.dump(state, f)
        out_path = tmp_path / "STRUCTURED_SUMMARY.md"
        generate_structured_summary(gen_dir, out_path)
        content = out_path.read_text()
        assert "Structured Summary" in content
        assert "cvoice_mamba" in content
        assert "WARNING" in content  # AUC < 0.5
        assert "Cross-Domain" in content
