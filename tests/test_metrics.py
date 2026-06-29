import math
import os
import subprocess
from pathlib import Path

import pandas as pd

from echolock.metrics import compute_auc, compute_eer, compute_f1_acc, compute_group_metrics, compute_metrics, group_metrics_to_summary


def test_metrics_basic():
    y = [0, 0, 1, 1]
    s = [0.05, 0.2, 0.8, 0.95]
    assert compute_auc(y, s) == 1.0
    assert compute_eer(y, s) == 0.0
    out = compute_f1_acc(y, s, threshold=0.5)
    assert out["acc"] == 1.0
    assert out["accuracy"] == 1.0
    assert out["f1"] == 1.0


def test_single_class_auc_eer_nan_and_group_reason():
    assert math.isnan(compute_auc([0, 0], [0.1, 0.2]))
    assert math.isnan(compute_eer([1, 1], [0.7, 0.8]))
    df = pd.DataFrame({
        "label": [0, 0, 1, 1],
        "prob_spoof": [0.1, 0.2, 0.7, 0.8],
        "domain": ["a", "a", "b", "b"],
        "attack": ["none", "none", "x", "x"],
        "codec": ["wav"] * 4,
        "replay": ["none"] * 4,
    })
    group, worst = compute_group_metrics(df)
    assert "single_class_group" in set(group["reason"])
    assert math.isnan(worst) or worst >= 0.0


def test_metrics_json_schema_and_group_summary_are_serializable():
    df = pd.DataFrame({
        "label": [0, 1, 0, 1, 0, 1],
        "prob_spoof": [0.1, 0.9, 0.2, 0.8, 0.7, 0.3],
        "domain": ["clean", "clean", "noisy", "noisy", "noisy", "noisy"],
        "attack": ["none", "vc", "none", "tts", "none", "tts"],
        "codec": ["wav", "wav", "mp3", "mp3", "aac", "aac"],
        "replay": ["none", "none", "room", "room", "none", "none"],
    })
    metrics = compute_metrics(df["label"], df["prob_spoof"], threshold=0.5)
    group_df, worst = compute_group_metrics(df, threshold=0.5)
    metrics["worst_group_eer"] = worst
    metrics["groups"] = group_metrics_to_summary(group_df)
    required = {"eer", "auc", "f1", "accuracy", "threshold_eer", "worst_group_eer", "num_samples", "groups"}
    assert required <= metrics.keys()
    assert metrics["acc"] == metrics["accuracy"]
    assert metrics["num_samples"] == len(df)
    assert set(metrics["groups"]) == {"domain", "attack", "codec", "replay"}
    assert metrics["groups"]["domain"]["clean"]["reason"] == "ok"


def test_optional_download_guard_uses_runtime_env_var():
    text = Path("scripts/download_optional_resources.sh").read_text()
    assert "${ECHOLOCK_ALLOW_BIG_DOWNLOAD:-0}" in text
    assert "if [[ \"0\" != \"1\" ]]" not in text
    env = os.environ.copy()
    env.pop("ECHOLOCK_ALLOW_BIG_DOWNLOAD", None)
    result = subprocess.run(["bash", "scripts/download_optional_resources.sh"], env=env, capture_output=True, text=True)
    assert result.returncode != 0
    assert "Large downloads are disabled" in result.stderr
    assert "placeholder for user-approved resource acquisition" not in result.stdout


def test_infer_backend_contract_is_structured_object():
    text = Path("echolock/infer.py").read_text()
    assert "\"backend\": {" in text
    assert "\"sequence_backend\"" in text
    assert "\"dual_branch\": True" in text
    assert "\"backend\": out[\"debug\"].get(\"sequence_backend\")" not in text


def test_demo_states_privacy_boundary_and_keeps_checkpoint_refusal():
    text = Path("echolock/demo.py").read_text()
    assert "raw audio is not stored by default" in text
    assert "semantic tokens are discarded before detection" in text
    assert "fallback tokenizer is a smoke-demo proxy" in text
    assert "not SafeEar-equivalent" in text
    assert "if not checkpoint.exists()" in text
    assert "missing_checkpoint" in text
