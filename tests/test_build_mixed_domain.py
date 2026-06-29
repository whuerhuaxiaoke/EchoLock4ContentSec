"""Tests for scripts/build_mixed_domain.py."""
import json
from pathlib import Path

import pandas as pd
import pytest


def _make_source_manifest(path: Path, n_bonafide=100, n_spoof=100, domain="test"):
    """Create a minimal source manifest for testing."""
    rows = []
    for i in range(n_bonafide):
        rows.append({
            "utt_id": f"bon_{i}", "path": f"/fake/bon_{i}.wav",
            "label": "bonafide", "attack": "none", "domain": domain,
            "language": "en", "codec": "wav", "replay": "none",
            "split": "train", "transcript": "",
        })
    for i in range(n_spoof):
        rows.append({
            "utt_id": f"spf_{i}", "path": f"/fake/spf_{i}.wav",
            "label": "spoof", "attack": "A01", "domain": domain,
            "language": "en", "codec": "wav", "replay": "none",
            "split": "train", "transcript": "",
        })
    pd.DataFrame(rows).to_csv(path, index=False)


class TestBuildMixedDomain:
    def test_basic_output(self, tmp_path):
        from scripts.build_mixed_domain import build_mixed_domain

        cv_dir = tmp_path / "cv"
        cv_dir.mkdir()
        asv_dir = tmp_path / "asv"
        asv_dir.mkdir()

        for split in ["train", "dev", "eval"]:
            _make_source_manifest(cv_dir / f"{split}.csv", 200, 200, domain="cvoicefake_small")
            _make_source_manifest(asv_dir / f"{split}.csv", 200, 200, domain="asvspoof2019_la_hf")

        out_dir = tmp_path / "mixed"
        report = build_mixed_domain(
            project_root=tmp_path,
            cv_dir=cv_dir,
            asv_dir=asv_dir,
            out_dir=out_dir,
            seed=42,
            train_cv_per_label=50,
            train_asv_per_label=30,
            dev_cv_per_label=20,
            dev_asv_per_label=10,
            eval_combined_cv_per_label=20,
            eval_combined_asv_per_label=15,
            eval_cv_per_label=20,
            eval_asv_per_label=15,
        )

        # Check train output
        train_df = pd.read_csv(out_dir / "train.csv")
        assert len(train_df) == (50 + 30) * 2  # per_label * 2 labels
        assert set(train_df["domain"].unique()) == {"cvoicefake_small", "asvspoof2019_la_hf"}

        # Check report exists
        assert (out_dir / "sampling_report.json").exists()

    def test_no_absolute_paths_in_script(self):
        """The script should not contain hardcoded absolute paths."""
        import subprocess
        script_path = Path(__file__).parent.parent / "scripts" / "build_mixed_domain.py"
        content = script_path.read_text()
        # Should not have hardcoded machine-specific absolute paths
        assert "/data/home/" not in content, "Script still contains hardcoded absolute server path"

    def test_eval_cvoicefake_only(self, tmp_path):
        from scripts.build_mixed_domain import build_mixed_domain

        cv_dir = tmp_path / "cv"
        cv_dir.mkdir()
        asv_dir = tmp_path / "asv"
        asv_dir.mkdir()

        for split in ["train", "dev", "eval"]:
            _make_source_manifest(cv_dir / f"{split}.csv", 200, 200, domain="cvoicefake_small")
            _make_source_manifest(asv_dir / f"{split}.csv", 200, 200, domain="asvspoof2019_la_hf")

        out_dir = tmp_path / "mixed"
        report = build_mixed_domain(
            project_root=tmp_path,
            cv_dir=cv_dir,
            asv_dir=asv_dir,
            out_dir=out_dir,
            seed=42,
            train_cv_per_label=10,
            train_asv_per_label=10,
            dev_cv_per_label=10,
            dev_asv_per_label=10,
            eval_combined_cv_per_label=10,
            eval_combined_asv_per_label=10,
            eval_cv_per_label=20,
            eval_asv_per_label=0,
        )

        eval_cv_df = pd.read_csv(out_dir / "eval_cvoicefake.csv")
        assert set(eval_cv_df["domain"].unique()) == {"cvoicefake_small"}
        assert len(eval_cv_df) == 40  # 20 per label * 2 labels

    def test_seed_reproducibility(self, tmp_path):
        from scripts.build_mixed_domain import build_mixed_domain

        cv_dir = tmp_path / "cv"
        cv_dir.mkdir()
        asv_dir = tmp_path / "asv"
        asv_dir.mkdir()
        for split in ["train", "dev", "eval"]:
            _make_source_manifest(cv_dir / f"{split}.csv", 100, 100, domain="cvoicefake_small")
            _make_source_manifest(asv_dir / f"{split}.csv", 100, 100, domain="asvspoof2019_la_hf")

        common = dict(project_root=tmp_path, cv_dir=cv_dir, asv_dir=asv_dir,
                      train_cv_per_label=10, train_asv_per_label=5,
                      dev_cv_per_label=5, dev_asv_per_label=3,
                      eval_combined_cv_per_label=5, eval_combined_asv_per_label=3,
                      eval_cv_per_label=5, eval_asv_per_label=3)

        out1 = tmp_path / "m1"
        build_mixed_domain(out_dir=out1, seed=42, **common)
        out2 = tmp_path / "m2"
        build_mixed_domain(out_dir=out2, seed=42, **common)

        df1 = pd.read_csv(out1 / "train.csv")
        df2 = pd.read_csv(out2 / "train.csv")
        pd.testing.assert_frame_equal(df1, df2)
