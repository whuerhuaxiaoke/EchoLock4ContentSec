# Privacy Boundary

EchoLock is designed so model training and inference operate on acoustic tokens after frontend extraction. The project intentionally avoids storing raw audio in token caches.

## Raw Audio Handling

Raw audio is loaded from the manifest path at dataset/inference time and passed to the frontend in memory. The default cache stores token tensors, masks, token shape, frontend name, privacy flags, source basename, and an audio hash.

## SpeechTokenizer Semantic Token Discard

The real SpeechTokenizer path loads `weights/speechtokenizer_hubert_avg/config.json` and `weights/speechtokenizer_hubert_avg/SpeechTokenizer.pt`. Official `encode` returns RVQ codes as `[Q,B,T]`; EchoLock normalizes this to `[B,Q,T]`, discards `codes[:1]` as the semantic layer, and keeps acoustic `codes[1:]`.

The real frontend privacy flags include:

```json
{
  "frontend": "speechtokenizer",
  "semantic_token_discarded": true,
  "raw_audio_persisted": false,
  "transcript_used": false,
  "acoustic_rvq_layers": 7,
  "warning": null
}
```

## Cache Boundary

`TokenCache` rejects cache files with top-level fields such as `waveform`, `audio`, `raw_audio`, `samples`, or `transcript`. `echolock/privacy.py` audits these files and writes `privacy_report.json`.

## Fallback Limitation

`privacy_proxy_tokenizer` is a deterministic STFT quantizer for engineering smoke tests. It is not equivalent to SafeEar privacy guarantees and should not be used to claim content privacy in real deployments.
