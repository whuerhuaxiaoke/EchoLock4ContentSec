"""Tests for classify_attack_source in echolock.experiments.analysis."""
import pytest


class TestClassifyAttackSource:
    def test_cvoicefake_domain(self):
        from echolock.experiments.analysis import classify_attack_source
        assert classify_attack_source("cvoicefake_small", "griffin_lim") == "cvoicefake"
        assert classify_attack_source("cvoicefake_small", "parallel_wavegan") == "cvoicefake"

    def test_asvspoof_domain(self):
        from echolock.experiments.analysis import classify_attack_source
        assert classify_attack_source("asvspoof2019_la_hf", "A07") == "asvspoof"
        assert classify_attack_source("asvspoof2019_la_hf", "A17") == "asvspoof"

    def test_cvoicefake_vocoder_names(self):
        from echolock.experiments.analysis import classify_attack_source
        for name in ["griffin_lim", "world", "parallel_wavegan", "style_melgan", "multiband_melgan"]:
            assert classify_attack_source("unknown_domain", name) == "cvoicefake", f"Failed for {name}"

    def test_asvspoof_attack_ids(self):
        from echolock.experiments.analysis import classify_attack_source
        for aid in ["A07", "A08", "A09", "A10", "A11", "A12", "A13", "A14", "A15", "A16", "A17", "A18", "A19"]:
            assert classify_attack_source("unknown_domain", aid) == "asvspoof", f"Failed for {aid}"

    def test_bonafide(self):
        from echolock.experiments.analysis import classify_attack_source
        assert classify_attack_source("any_domain", "none") == "bonafide"

    def test_unknown(self):
        from echolock.experiments.analysis import classify_attack_source
        assert classify_attack_source("weird_domain", "some_weird_attack") == "unknown"

    def test_domain_takes_precedence(self):
        from echolock.experiments.analysis import classify_attack_source
        # Even with an ASVspoof-style attack ID, domain determines source
        assert classify_attack_source("cvoicefake_small", "A07") == "cvoicefake"
        assert classify_attack_source("asvspoof2019_la_hf", "griffin_lim") == "asvspoof"

    def test_report_md_attribution_fix(self):
        """Verify that A17/A18/A19 are ASVspoof attacks, not CVoiceFake.

        The REPORT.md incorrectly stated A17/A18/A19 are CVoiceFake attacks.
        In reality: Axx = ASVspoof attack IDs; griffin_lim/world/etc = CVoiceFake attacks.
        """
        from echolock.experiments.analysis import classify_attack_source
        # A17, A18, A19 are ASVspoof attack IDs
        for aid in ["A17", "A18", "A19"]:
            assert classify_attack_source("asvspoof2019_la_hf", aid) == "asvspoof"
        # griffin_lim is a CVoiceFake attack
        assert classify_attack_source("cvoicefake_small", "griffin_lim") == "cvoicefake"
