# Architecture

```text
Audio file
  -> frontend
     -> SpeechTokenizer strict frontend when config/checkpoint are supplied
        -> official encode returns codes [Q,B,T]
        -> drop semantic codes[:1]
        -> keep acoustic codes[1:] and normalize to [B,Q,T]
     -> fallback privacy_proxy_tokenizer for engineering smoke tests
  -> AcousticTokenBatch tokens [B,Q,T], mask [B,T]
  -> token embeddings per codebook
  -> shuffle-aware packing + conv/linear bottleneck
  -> temporal branch: BiMambaBlock or fallback BiGRU
  -> spectral/codebook branch: codebook aggregation + depthwise temporal conv
  -> cross-attention + gated fusion
  -> attention pooling
  -> spoof logit and calibrated threshold decision
```

## Modules

- `echolock/tokenizers/speech_tokenizer_frontend.py`: lazy SpeechTokenizer wrapper, strict mode, semantic-token discard, acoustic-only privacy flags, fallback routing for non-strict smoke use.
- `echolock/tokenizers/acoustic_fallback.py`: deterministic STFT quantization frontend for engineering tests.
- `echolock/tokenizers/cache.py`: saves tokens and metadata only, never waveform or transcript.
- `echolock/models/echolock.py`: detector composition.
- `echolock/models/bimamba.py`: optional `mamba_ssm` backend with BiGRU fallback.
- `echolock/models/losses.py`: BCE, supervised contrastive loss, and EBM-style bonafide compactness / spoof separation proxy.
- `echolock/train.py`, `eval.py`, `infer.py`, `demo.py`: runnable command paths.

## Artifact Boundaries

- Fallback smoke artifacts: `artifacts/smoke/`.
- Real SpeechTokenizer smoke artifacts: `artifacts/smoke_speechtokenizer/`.
- Loop/reproducibility logs: `artifacts/followup/`.
