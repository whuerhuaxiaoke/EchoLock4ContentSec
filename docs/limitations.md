# Limitations

- Smoke data is synthetic and does not prove real-world anti-spoofing performance.
- SpeechTokenizer acoustic tokens reduce content exposure compared with raw audio pipelines, but this scaffold is not a formal SafeEar reproduction or privacy proof.
- The first SpeechTokenizer RVQ layer is treated as semantic and discarded; this assumption follows common SpeechTokenizer usage and is verified by shape/layer handling, not by a content leakage audit.
- The fallback tokenizer is not SafeEar and does not provide equivalent privacy guarantees.
- No real benchmark metrics are included unless the user runs licensed datasets and training.
- The BiGRU fallback is not Mamba and may have different speed, memory, and accuracy behavior.
- The demo is not production security software and should not be treated as a forensic authority.
- Dataset license/access review is required before downloading or redistributing third-party data.
- CVoiceFake download remains disabled unless `ECHOLOCK_ALLOW_BIG_DOWNLOAD=1` is explicitly set.
