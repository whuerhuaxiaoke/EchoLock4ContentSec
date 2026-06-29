import torch

from echolock.tokenizers.acoustic_fallback import FallbackAcousticTokenizer
from echolock.tokenizers.cache import TokenCache
from echolock.privacy import inspect_token_cache


def test_fallback_frontend_privacy_flags(tmp_path):
    tok = FallbackAcousticTokenizer(num_codebooks=4, num_bins=32)
    wav = torch.sin(torch.linspace(0, 20, 1600))
    batch = tok.encode(wav, 16000)
    assert batch.tokens.ndim == 3
    assert batch.tokens.shape[1] == 4
    assert batch.mask.shape[-1] == batch.tokens.shape[-1]
    assert batch.frontend_name == "privacy_proxy_tokenizer"
    assert batch.privacy_flags["semantic_token_discarded"] is True
    assert batch.privacy_flags["raw_audio_persisted"] is False


def test_token_cache_no_waveform(tmp_path):
    tok = FallbackAcousticTokenizer(num_codebooks=2, num_bins=16)
    batch = tok.encode(torch.randn(2000), 16000)
    cache = TokenCache(tmp_path)
    cache.save("abc", batch, audio_hash="hash", source_path="x.wav")
    report = inspect_token_cache(tmp_path)
    assert report["status"] == "pass"
