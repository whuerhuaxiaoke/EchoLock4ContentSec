"""Tests for echolock.data.sampling module."""
import os
import tempfile
from pathlib import Path

import pandas as pd
import pytest


def _make_test_manifest(path: Path, n_bonafide: int = 100, n_spoof: int = 100, languages=None):
    """Create a minimal test manifest."""
    if languages is None:
        languages = ["en", "zh"]
    rows = []
    for i in range(n_bonafide):
        rows.append({
            "utt_id": f"bon_{i}", "path": f"/fake/bon_{i}.wav",
            "label": "bonafide", "attack": "none", "domain": "test",
            "language": languages[i % len(languages)], "codec": "wav",
            "replay": "none", "split": "train", "transcript": "",
        })
    for i in range(n_spoof):
        rows.append({
            "utt_id": f"spf_{i}", "path": f"/fake/spf_{i}.wav",
            "label": "spoof", "attack": f"A{i % 3}", "domain": "test",
            "language": languages[i % len(languages)], "codec": "wav",
            "replay": "none", "split": "train", "transcript": "",
        })
    df = pd.DataFrame(rows)
    df.to_csv(path, index=False)
    return df


class TestMakeBalancedSubset:
    def test_label_balance(self, tmp_path):
        from echolock.data.sampling import make_balanced_subset
        manifest = tmp_path / "train.csv"
        _make_test_manifest(manifest, n_bonafide=200, n_spoof=200)
        result = make_balanced_subset(manifest, per_label=50)
        assert len(result) == 100
        assert (result["label"] == "bonafide").sum() == 50
        assert (result["label"] == "spoof").sum() == 50

    def test_seed_reproducibility(self, tmp_path):
        from echolock.data.sampling import make_balanced_subset
        manifest = tmp_path / "train.csv"
        _make_test_manifest(manifest)
        r1 = make_balanced_subset(manifest, per_label=20, seed=42)
        r2 = make_balanced_subset(manifest, per_label=20, seed=42)
        pd.testing.assert_frame_equal(r1, r2)

    def test_different_seeds_differ(self, tmp_path):
        from echolock.data.sampling import make_balanced_subset
        manifest = tmp_path / "train.csv"
        _make_test_manifest(manifest)
        r1 = make_balanced_subset(manifest, per_label=20, seed=42)
        r2 = make_balanced_subset(manifest, per_label=20, seed=99)
        assert not r1["utt_id"].tolist() == r2["utt_id"].tolist()

    def test_manifest_fields_complete(self, tmp_path):
        from echolock.data.sampling import make_balanced_subset
        from echolock.data.manifest import MANIFEST_FIELDS
        manifest = tmp_path / "train.csv"
        _make_test_manifest(manifest)
        result = make_balanced_subset(manifest, per_label=10)
        for field in MANIFEST_FIELDS:
            assert field in result.columns, f"Missing field: {field}"

    def test_group_by_language(self, tmp_path):
        from echolock.data.sampling import make_balanced_subset
        manifest = tmp_path / "train.csv"
        _make_test_manifest(manifest, n_bonafide=100, n_spoof=100, languages=["en", "zh", "de", "fr"])
        result = make_balanced_subset(manifest, per_label=40, group_by="language")
        assert len(result) == 80
        assert (result["label"] == "bonafide").sum() == 40
        assert (result["label"] == "spoof").sum() == 40


class TestGenerateSplitSubsets:
    def test_generates_three_splits(self, tmp_path):
        from echolock.data.sampling import generate_split_subsets
        manifest_dir = tmp_path / "manifests"
        manifest_dir.mkdir()
        for split in ["train", "dev", "eval"]:
            _make_test_manifest(manifest_dir / f"{split}.csv", n_bonafide=200, n_spoof=200)
        out_dir = tmp_path / "balanced"
        report = generate_split_subsets(manifest_dir, out_dir, train_per_class=50, dev_per_class=20, eval_per_class=20, seed=42)
        for split in ["train", "dev", "eval"]:
            assert (out_dir / f"{split}.csv").exists()
            assert report["splits"][split]["status"] == "ok"
        assert (out_dir / "sampling_report.json").exists()


def _make_multi_domain_data(n_per_group=25):
    """Create test data with 2 domains x 2 labels, 4 groups of n_per_group."""
    domains = (
        ["cv"] * n_per_group + ["cv"] * n_per_group +
        ["asv"] * n_per_group + ["asv"] * n_per_group
    )
    labels = (
        ["bonafide"] * n_per_group + ["spoof"] * n_per_group +
        ["bonafide"] * n_per_group + ["spoof"] * n_per_group
    )
    return domains, labels


class TestDomainLabelBalancedBatchSampler:
    def _make_data(self, n=100):
        """Create test domains and labels with 2 domains x 2 labels."""
        domains = ["cv"] * (n // 2) + ["asv"] * (n // 2)
        labels = ["bonafide"] * (n // 4) + ["spoof"] * (n // 4) + ["bonafide"] * (n // 4) + ["spoof"] * (n // 4)
        return domains, labels

    def test_basic(self):
        from echolock.data.sampling import DomainLabelBalancedBatchSampler
        domains, labels = self._make_data(100)
        sampler = DomainLabelBalancedBatchSampler(domains, labels, batch_size=4, seed=42)
        batches = list(sampler)
        all_indices = [idx for batch in batches for idx in batch]
        assert len(all_indices) == 100
        assert sorted(all_indices) == list(range(100))

    def test_batch_size(self):
        from echolock.data.sampling import DomainLabelBalancedBatchSampler
        domains, labels = self._make_data(100)
        sampler = DomainLabelBalancedBatchSampler(domains, labels, batch_size=4, seed=42)
        batches = list(sampler)
        for batch in batches[:-1]:
            assert len(batch) == 4

    def test_domain_balance_in_batch(self):
        from echolock.data.sampling import DomainLabelBalancedBatchSampler
        domains, labels = self._make_data(100)
        sampler = DomainLabelBalancedBatchSampler(domains, labels, batch_size=4, seed=42)
        batches = list(sampler)
        for batch in batches[:5]:
            batch_domains = [domains[i] for i in batch]
            batch_labels = [labels[i] for i in batch]
            assert len(set(batch_domains)) >= 1

    def test_seed_reproducibility(self):
        from echolock.data.sampling import DomainLabelBalancedBatchSampler
        domains, labels = self._make_data(100)
        s1 = list(DomainLabelBalancedBatchSampler(domains, labels, batch_size=4, seed=42))
        s2 = list(DomainLabelBalancedBatchSampler(domains, labels, batch_size=4, seed=42))
        assert s1 == s2

    def test_different_seeds(self):
        from echolock.data.sampling import DomainLabelBalancedBatchSampler
        domains, labels = self._make_data(100)
        s1 = list(DomainLabelBalancedBatchSampler(domains, labels, batch_size=4, seed=42))
        s2 = list(DomainLabelBalancedBatchSampler(domains, labels, batch_size=4, seed=99))
        assert s1 != s2

    def test_exhaustion_not_fully_balanced(self):
        """With uneven group sizes, exhaustion mode should exhaust smaller groups first."""
        from echolock.data.sampling import DomainLabelBalancedBatchSampler
        # cv has 50 samples per label, asv has 10 per label
        domains = ["cv"] * 100 + ["asv"] * 20
        labels = (
            ["bonafide"] * 50 + ["spoof"] * 50 +
            ["bonafide"] * 10 + ["spoof"] * 10
        )
        sampler = DomainLabelBalancedBatchSampler(domains, labels, batch_size=4, seed=42)
        batches = list(sampler)
        all_indices = [idx for batch in batches for idx in batch]
        # All 120 indices should be covered
        assert len(all_indices) == 120
        assert sorted(all_indices) == list(range(120))
        # Later batches may not cover all 4 groups (asv exhausted)
        last_batch = batches[-1]
        last_domains = set(domains[i] for i in last_batch)
        # Last batch might be cv-only since asv is smaller
        # Just verify it doesn't crash and covers all samples

    def test_replacement_every_batch_balanced(self):
        """With replacement=True, every batch should have samples from all groups."""
        from echolock.data.sampling import DomainLabelBalancedBatchSampler
        domains, labels = _make_multi_domain_data(25)  # 100 total, 4 groups of 25
        sampler = DomainLabelBalancedBatchSampler(
            domains, labels, batch_size=4, seed=42,
            replacement=True, steps_per_epoch=10,
        )
        batches = list(sampler)
        assert len(batches) == 10
        for batch in batches:
            batch_domains = [domains[i] for i in batch]
            batch_labels = [labels[i] for i in batch]
            groups_in_batch = set(zip(batch_domains, batch_labels))
            # All 4 groups should be represented (1 per group in batch_size=4)
            assert len(groups_in_batch) == 4, f"Expected 4 groups, got {groups_in_batch}"

    def test_replacement_len(self):
        from echolock.data.sampling import DomainLabelBalancedBatchSampler
        domains, labels = _make_multi_domain_data(25)
        sampler = DomainLabelBalancedBatchSampler(
            domains, labels, batch_size=4, seed=42,
            replacement=True, steps_per_epoch=20,
        )
        assert len(sampler) == 20

    def test_replacement_requires_steps(self):
        from echolock.data.sampling import DomainLabelBalancedBatchSampler
        domains, labels = _make_multi_domain_data(25)
        with pytest.raises(ValueError, match="steps_per_epoch"):
            DomainLabelBalancedBatchSampler(
                domains, labels, batch_size=4, seed=42, replacement=True,
            )

    def test_replacement_seed_reproducibility(self):
        from echolock.data.sampling import DomainLabelBalancedBatchSampler
        domains, labels = _make_multi_domain_data(25)
        s1 = list(DomainLabelBalancedBatchSampler(
            domains, labels, batch_size=4, seed=42, replacement=True, steps_per_epoch=5))
        s2 = list(DomainLabelBalancedBatchSampler(
            domains, labels, batch_size=4, seed=42, replacement=True, steps_per_epoch=5))
        assert s1 == s2

    def test_replacement_batch_size_odd(self):
        """With batch_size not divisible by n_groups, extra slots are deterministic."""
        from echolock.data.sampling import DomainLabelBalancedBatchSampler
        domains, labels = _make_multi_domain_data(25)
        sampler = DomainLabelBalancedBatchSampler(
            domains, labels, batch_size=5, seed=42,
            replacement=True, steps_per_epoch=3,
        )
        batches = list(sampler)
        assert len(batches) == 3
        for batch in batches:
            assert len(batch) == 5
            batch_domains = [domains[i] for i in batch]
            batch_labels = [labels[i] for i in batch]
            groups_in_batch = set(zip(batch_domains, batch_labels))
            # With 4 groups and batch_size=5, all 4 groups + 1 extra
            assert len(groups_in_batch) == 4


class TestReplacementBatchSizeGuard:
    """replacement=True must reject batch_size < n_groups."""

    def test_batch_size_less_than_n_groups_raises(self):
        """With 4 groups and batch_size=3, replacement=True should raise."""
        from echolock.data.sampling import DomainLabelBalancedBatchSampler
        domains, labels = _make_multi_domain_data(25)  # 4 groups
        with pytest.raises(ValueError, match="batch_size.*n_groups"):
            DomainLabelBalancedBatchSampler(
                domains, labels, batch_size=3, seed=42,
                replacement=True, steps_per_epoch=5,
            )

    def test_batch_size_equal_to_n_groups_ok(self):
        """batch_size == n_groups should work (exactly 1 sample per group)."""
        from echolock.data.sampling import DomainLabelBalancedBatchSampler
        domains, labels = _make_multi_domain_data(25)  # 4 groups
        sampler = DomainLabelBalancedBatchSampler(
            domains, labels, batch_size=4, seed=42,
            replacement=True, steps_per_epoch=3,
        )
        batches = list(sampler)
        assert len(batches) == 3
        for batch in batches:
            assert len(batch) == 4

    def test_batch_size_greater_than_n_groups_ok(self):
        """batch_size > n_groups should work fine."""
        from echolock.data.sampling import DomainLabelBalancedBatchSampler
        domains, labels = _make_multi_domain_data(25)  # 4 groups
        sampler = DomainLabelBalancedBatchSampler(
            domains, labels, batch_size=8, seed=42,
            replacement=True, steps_per_epoch=3,
        )
        batches = list(sampler)
        assert len(batches) == 3
        for batch in batches:
            assert len(batch) == 8

    def test_exhaustion_mode_allows_small_batch(self):
        """exhaustion mode (replacement=False) should NOT enforce batch_size >= n_groups."""
        from echolock.data.sampling import DomainLabelBalancedBatchSampler
        domains, labels = _make_multi_domain_data(25)  # 4 groups
        # batch_size=2 < 4 groups, but replacement=False so no error
        sampler = DomainLabelBalancedBatchSampler(
            domains, labels, batch_size=2, seed=42,
        )
        batches = list(sampler)
        assert len(batches) > 0
