from pathlib import Path

import pytest
import torch

from echolock.tokenizers.speech_tokenizer_frontend import SpeechTokenizerFrontend

CONFIG = Path("weights/speechtokenizer_hubert_avg/config.json")
CHECKPOINT = Path("weights/speechtokenizer_hubert_avg/SpeechTokenizer.pt")

try:
    import speechtokenizer  # noqa: F401
    _HAS_SPEECH_TOKENIZER_PKG = True
except ImportError:
    _HAS_SPEECH_TOKENIZER_PKG = False

_WEIGHTS_PRESENT = CONFIG.exists() and CHECKPOINT.exists()


@pytest.mark.skipif(
    not _WEIGHTS_PRESENT,
    reason="SpeechTokenizer weights are not present",
)
@pytest.mark.skipif(
    not _HAS_SPEECH_TOKENIZER_PKG,
    reason="speechtokenizer package is not installed (weights present but package missing)",
)
def test_real_speechtokenizer_frontend_discards_semantic_layer():
    frontend = SpeechTokenizerFrontend(
        sample_rate=16000,
        num_codebooks=7,
        num_bins=1024,
        config_path=str(CONFIG),
        checkpoint_path=str(CHECKPOINT),
        strict=True,
        discard_semantic=True,
        max_frames=12,
    )
    wav = torch.sin(torch.linspace(0, 32, 3200))
    model = frontend._load_model()
    raw_codes = model.encode(wav.view(1, 1, -1), n_q=8)
    codes = frontend._normalise_codes(raw_codes)
    semantic = codes[:, :1, :]
    acoustic = codes[:, 1:, :]

    batch = frontend.encode(wav, 16000)

    assert codes.ndim == 3
    assert codes.shape[0] == 1
    assert semantic.shape[1] == 1
    assert acoustic.shape[1] == 7
    assert batch.tokens.shape[0] == 1
    assert batch.tokens.shape[1] == acoustic.shape[1]
    assert batch.tokens.shape[-1] <= 12
    assert torch.equal(batch.tokens, acoustic[:, :, : batch.tokens.shape[-1]])
    assert batch.mask.shape == (1, batch.tokens.shape[-1])
    assert batch.frontend_name == "speechtokenizer"
    assert batch.privacy_flags["frontend"] == "speechtokenizer"
    assert batch.privacy_flags["semantic_token_discarded"] is True
    assert batch.privacy_flags["raw_audio_persisted"] is False
    assert batch.privacy_flags["acoustic_rvq_layers"] == 7
    assert batch.privacy_flags["warning"] is None
