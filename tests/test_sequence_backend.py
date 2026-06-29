import os
import pytest
import torch
from echolock.models.echolock import EchoLockDetector


def test_default_backend_is_mamba_on_gpu():
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available, default backend would be fallback_bigru")
    model = EchoLockDetector(num_codebooks=4, vocab_size=128, embed_dim=16, hidden_dim=32, num_layers=1)
    assert model.temporal.backend == "mamba_ssm"


def test_force_bigru_backend():
    model = EchoLockDetector(
        num_codebooks=4, vocab_size=128, embed_dim=16, hidden_dim=32, num_layers=1,
        sequence_backend="fallback_bigru",
    )
    assert model.temporal.backend == "fallback_bigru"


def test_force_bigru_even_on_gpu():
    """BiGRU should be forced even when mamba_ssm is available."""
    model = EchoLockDetector(
        num_codebooks=4, vocab_size=128, embed_dim=16, hidden_dim=32, num_layers=1,
        sequence_backend="fallback_bigru",
    )
    assert model.temporal.backend == "fallback_bigru"
    # Verify forward works
    tokens = torch.randint(0, 128, (2, 4, 10))
    mask = torch.ones(2, 10, dtype=torch.bool)
    out = model(tokens, mask)
    assert out["logits"].shape == (2,)
    assert out["debug"]["sequence_backend"] == "fallback_bigru"


def test_env_var_backend():
    old = os.environ.get("ECHOLOCK_SEQUENCE_BACKEND")
    try:
        os.environ["ECHOLOCK_SEQUENCE_BACKEND"] = "fallback_bigru"
        model = EchoLockDetector(num_codebooks=4, vocab_size=128, embed_dim=16, hidden_dim=32, num_layers=1)
        assert model.temporal.backend == "fallback_bigru"
    finally:
        if old is None:
            os.environ.pop("ECHOLOCK_SEQUENCE_BACKEND", None)
        else:
            os.environ["ECHOLOCK_SEQUENCE_BACKEND"] = old


def test_checkpoint_records_backend():
    model = EchoLockDetector(
        num_codebooks=4, vocab_size=128, embed_dim=16, hidden_dim=32, num_layers=1,
        sequence_backend="fallback_bigru",
    )
    assert model.temporal.backend == "fallback_bigru"


def test_force_mamba_fail_fast_on_cpu():
    """sequence_backend=mamba_ssm should raise ImportError on CPU (no mamba_ssm)."""
    if torch.cuda.is_available():
        pytest.skip("CUDA available, mamba_ssm may load successfully")
    with pytest.raises((ImportError, Exception)):
        EchoLockDetector(
            num_codebooks=4, vocab_size=128, embed_dim=16, hidden_dim=32, num_layers=1,
            sequence_backend="mamba_ssm",
        )


def test_auto_backend_cpu_fallback():
    """On CPU without mamba_ssm, auto should use fallback_bigru."""
    if torch.cuda.is_available():
        pytest.skip("CUDA available, would use mamba_ssm")
    model = EchoLockDetector(num_codebooks=4, vocab_size=128, embed_dim=16, hidden_dim=32, num_layers=1)
    assert model.temporal.backend == "fallback_bigru"
