"""Static checks for shell wrapper scripts."""
import re
from pathlib import Path

import pytest

SCRIPTS_DIR = Path(__file__).resolve().parent.parent / "scripts"
SHELL_SCRIPTS = list(SCRIPTS_DIR.glob("*.sh"))

# Patterns that must NOT appear in tracked shell scripts
FORBIDDEN_PATTERNS = [
    re.compile(r"^cd\s+/data/home/", re.MULTILINE),
    re.compile(r"/data/home/[A-Za-z0-9_.-]+", re.MULTILINE),
]


@pytest.mark.parametrize("script", SHELL_SCRIPTS, ids=lambda p: p.name)
def test_no_hardcoded_remote_paths(script):
    """Shell scripts must not hardcode machine-specific absolute home paths."""
    content = script.read_text()
    for pattern in FORBIDDEN_PATTERNS:
        matches = pattern.findall(content)
        assert not matches, (
            f"{script.name} contains hardcoded remote path: {matches}"
        )


@pytest.mark.parametrize("script", SHELL_SCRIPTS, ids=lambda p: p.name)
def test_uses_portable_project_root(script):
    """Shell scripts that cd to a project path should use SCRIPT_DIR/PROJECT_ROOT."""
    content = script.read_text()
    # Only check scripts that actually cd somewhere (path-dependent scripts)
    if "cd " not in content:
        pytest.skip(f"{script.name} does not cd anywhere — no portability concern")
    assert "SCRIPT_DIR" in content, (
        f"{script.name} uses 'cd' but does not use SCRIPT_DIR for portable path detection"
    )


@pytest.mark.parametrize("script", SHELL_SCRIPTS, ids=lambda p: p.name)
def test_env_sh_source_has_existence_check(script):
    """If script sources env.sh, it should check existence first."""
    content = script.read_text()
    if "source " in content and "env.sh" in content:
        assert "if [ -f" in content or "[ -f" in content, (
            f"{script.name} sources env.sh without checking existence first"
        )


class TestRunAnalysisPipeline:
    """Tests specific to run_analysis_pipeline.sh."""

    @pytest.fixture
    def pipeline_script(self):
        return SCRIPTS_DIR / "run_analysis_pipeline.sh"

    def test_no_single_dev_predictions_param(self, pipeline_script):
        """run_analysis_pipeline.sh must not accept single --dev-predictions for argument parsing."""
        content = pipeline_script.read_text()
        # Should not have a single --dev-predictions in the argument parsing section
        # Look for the argument parsing section
        arg_parsing_section = content[content.find("while [[ $# -gt 0 ]]"):]
        arg_parsing_section = arg_parsing_section[:arg_parsing_section.find("done") + 4]
        # The argument parsing should not contain --dev-predictions
        assert "--dev-predictions)" not in arg_parsing_section, (
            "run_analysis_pipeline.sh still uses single --dev-predictions in argument parsing"
        )

    def test_has_mamba_dev_predictions_param(self, pipeline_script):
        """run_analysis_pipeline.sh must accept --mamba-dev-predictions."""
        content = pipeline_script.read_text()
        assert "--mamba-dev-predictions" in content, (
            "run_analysis_pipeline.sh missing --mamba-dev-predictions parameter"
        )

    def test_has_bigru_dev_predictions_param(self, pipeline_script):
        """run_analysis_pipeline.sh must accept --bigru-dev-predictions."""
        content = pipeline_script.read_text()
        assert "--bigru-dev-predictions" in content, (
            "run_analysis_pipeline.sh missing --bigru-dev-predictions parameter"
        )

    def test_mamba_calibration_uses_mamba_dev_pred(self, pipeline_script):
        """Mamba calibration command should use MAMBA_DEV_PRED variable."""
        content = pipeline_script.read_text()
        # Find the Mamba calibration section
        mamba_section = content[content.find("Running Mamba formal calibration"):]
        mamba_section = mamba_section[:mamba_section.find("Running BiGRU formal calibration")]
        assert "MAMBA_DEV_PRED" in mamba_section, (
            "Mamba calibration does not use MAMBA_DEV_PRED variable"
        )

    def test_bigru_calibration_uses_bigru_dev_pred(self, pipeline_script):
        """BiGRU calibration command should use BIGRU_DEV_PRED variable."""
        content = pipeline_script.read_text()
        # Find the BiGRU calibration section
        bigru_section = content[content.find("Running BiGRU formal calibration"):]
        assert "BIGRU_DEV_PRED" in bigru_section, (
            "BiGRU calibration does not use BIGRU_DEV_PRED variable"
        )

    def test_score_analysis_per_model(self, pipeline_script):
        """score_analysis should be called separately for each model with respective dev predictions."""
        content = pipeline_script.read_text()
        # Should have separate score_summary files for each model
        assert "score_summary_mamba.csv" in content, (
            "Missing separate score summary for Mamba"
        )
        assert "score_summary_bigru.csv" in content, (
            "Missing separate score summary for BiGRU"
        )

    def test_no_eval_as_dev_fallback(self, pipeline_script):
        """No eval-as-dev fallback logic should exist."""
        content = pipeline_script.read_text()
        forbidden = [
            "eval_combined",
            "proxy",
            "eval-as-dev",
            "eval_as_dev",
        ]
        for pattern in forbidden:
            assert pattern not in content, (
                f"run_analysis_pipeline.sh contains forbidden fallback pattern: {pattern}"
            )

    def test_bash_syntax_check(self, pipeline_script):
        """Script should pass bash -n syntax check."""
        import subprocess
        result = subprocess.run(
            ["bash", "-n", str(pipeline_script)],
            capture_output=True,
            text=True
        )
        assert result.returncode == 0, (
            f"bash -n syntax check failed: {result.stderr}"
        )
