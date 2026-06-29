from pathlib import Path

import yaml


def test_smoke_config_contract():
    cfg = yaml.safe_load(Path("configs/smoke.yaml").read_text())
    assert cfg["data"]["train_manifest"] == "data/smoke/train.csv"
    assert cfg["frontend"]["name"] == "fallback"
    assert cfg["train"]["out_dir"] == "artifacts/smoke"


def test_run_smoke_script_contains_training_command_but_test_does_not_execute_it():
    text = Path("scripts/run_smoke.sh").read_text()
    assert "python -m echolock.train --config configs/smoke.yaml" in text
