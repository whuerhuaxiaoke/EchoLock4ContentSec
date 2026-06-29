from __future__ import annotations

import json
from pathlib import Path

import torch

from echolock.data.dataset import load_audio
from echolock.tokenizers.speech_tokenizer_frontend import SpeechTokenizerFrontend

CONFIG = Path("weights/speechtokenizer_hubert_avg/config.json")
CHECKPOINT = Path("weights/speechtokenizer_hubert_avg/SpeechTokenizer.pt")
AUDIO = Path("data/smoke/wav/sample_0001.wav")
OUT = Path("artifacts/followup/speechtokenizer_encode_check.json")


def main() -> None:
    if not CONFIG.exists() or not CHECKPOINT.exists():
        raise FileNotFoundError(f"missing SpeechTokenizer weights: {CONFIG} {CHECKPOINT}")
    frontend = SpeechTokenizerFrontend(
        sample_rate=16000,
        num_codebooks=7,
        num_bins=1024,
        config_path=str(CONFIG),
        checkpoint_path=str(CHECKPOINT),
        strict=True,
        discard_semantic=True,
        max_frames=64,
    )
    wav, sr = load_audio(AUDIO, 16000)
    wav = wav[: int(0.4 * sr)]
    model = frontend._load_model()
    raw_codes = model.encode(wav.view(1, 1, -1), n_q=8)
    codes = frontend._normalise_codes(raw_codes)
    semantic = codes[:, :1, :]
    acoustic = codes[:, 1:, :]
    batch = frontend.encode(wav, sr)
    result = {
        "audio": str(AUDIO),
        "raw_codes_shape_qbt_or_bqt": list(torch.as_tensor(raw_codes).shape),
        "normalised_codes_shape_bqt": list(codes.shape),
        "semantic_codes_slice": "codes[:, :1, :]",
        "semantic_shape_bqt": list(semantic.shape),
        "acoustic_codes_slice": "codes[:, 1:, :]",
        "acoustic_shape_bqt": list(acoustic.shape),
        "frontend_tokens_shape_bqt": list(batch.tokens.shape),
        "frontend_mask_shape_bt": list(batch.mask.shape),
        "frontend": batch.frontend_name,
        "privacy_flags": batch.privacy_flags,
        "acoustic_equals_wrapper_prefix": bool(torch.equal(batch.tokens, acoustic[:, :, : batch.tokens.shape[-1]])),
    }
    if result["frontend"] != "speechtokenizer":
        raise AssertionError(result)
    if result["privacy_flags"].get("semantic_token_discarded") is not True:
        raise AssertionError(result)
    if result["privacy_flags"].get("raw_audio_persisted") is not False:
        raise AssertionError(result)
    if result["privacy_flags"].get("acoustic_rvq_layers") != 7:
        raise AssertionError(result)
    if result["semantic_shape_bqt"][1] != 1 or result["acoustic_shape_bqt"][1] != 7:
        raise AssertionError(result)
    if not result["acoustic_equals_wrapper_prefix"]:
        raise AssertionError(result)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
