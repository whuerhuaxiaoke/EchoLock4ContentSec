import torch

from echolock.models.echolock import EchoLockDetector


def test_model_forward_shapes():
    # Always use fallback_bigru since this test runs on CPU
    model = EchoLockDetector(
        num_codebooks=4, vocab_size=128, embed_dim=16, hidden_dim=32, num_layers=1,
        sequence_backend="fallback_bigru",
    )
    tokens = torch.randint(0, 128, (3, 4, 21))
    mask = torch.ones(3, 21, dtype=torch.bool)
    out = model(tokens, mask)
    assert out["logits"].shape == (3,)
    assert out["prob_spoof"].shape == (3,)
    assert out["embedding"].shape == (3, 32)
    assert out["attn"].shape == (3, 21)
    assert out["debug"]["sequence_backend"] in {"mamba_ssm", "fallback_bigru"}
