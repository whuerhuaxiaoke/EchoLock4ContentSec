# EchoLock Follow-up Loop Report

## Status

Complete. Real SpeechTokenizer acoustic-token smoke loop passed on remote host `bh` in `<PROJECT_ROOT>`.

## Key Results

- `torch` / `torchaudio`: `2.11.0+cpu` / `2.11.0+cpu` after replacing a broken CUDA-linked `torchaudio` wheel.
- `speechtokenizer`: `1.0.1` with missing runtime imports supplied (`beartype`, `tensorboard`).
- Weights present:
  - `weights/speechtokenizer_hubert_avg/config.json` (906 bytes)
  - `weights/speechtokenizer_hubert_avg/SpeechTokenizer.pt` (481906997 bytes)
- Remote Hugging Face download was blocked by `[Errno 101] Network is unreachable`; local `curl` streamed the same HF resource through `ssh` into the remote project and succeeded.

## Encode Verification

`artifacts/followup/verify_speechtokenizer_encode.py` loaded the official model and wrote `artifacts/followup/speechtokenizer_encode_check.json`.

- Raw official `encode` shape: `[8, 1, 20]`.
- Normalized internal shape: `[1, 8, 20]`.
- Semantic slice `codes[:, :1, :]`: `[1, 1, 20]`.
- Acoustic slice `codes[:, 1:, :]`: `[1, 7, 20]`.
- Frontend output `[B,Q,T]`: `[1, 7, 20]`.
- Wrapper acoustic output equals direct `codes[1:]` prefix: `True`.

## Commands Passed

```bash
python artifacts/followup/verify_speechtokenizer_encode.py
python -m compileall -q echolock scripts tests artifacts/followup/verify_speechtokenizer_encode.py
python -m pytest -q
python -m echolock.train --config configs/smoke_speechtokenizer.yaml
python -m echolock.eval --config configs/smoke_speechtokenizer.yaml --checkpoint artifacts/smoke_speechtokenizer/checkpoint.pt --manifest data/smoke/eval.csv --out artifacts/smoke_speechtokenizer
python -m echolock.infer --checkpoint artifacts/smoke_speechtokenizer/checkpoint.pt --audio data/smoke/wav/sample_0001.wav --json | tee artifacts/smoke_speechtokenizer/infer_sample_0001.json
```

Pytest result: `12 passed, 4 warnings`.

## Metrics

```json
{
  "f1": 0.0,
  "accuracy": 0.5,
  "eer": 0.4,
  "auc": 0.61,
  "threshold_eer": 0.4741617441177368,
  "threshold": 0.5,
  "num_samples": 20,
  "worst_group_eer": 0.4222222222222222
}
```

## Inference Privacy Flags

```json
{
  "semantic_token_discarded": true,
  "raw_audio_persisted": false,
  "transcript_used": false,
  "frontend": "speechtokenizer",
  "acoustic_rvq_layers": 7,
  "warning": null,
  "speech_tokenizer_checkpoint": "SpeechTokenizer.pt"
}
```

## Artifacts

- `artifacts/smoke_speechtokenizer/checkpoint.pt`
- `artifacts/smoke_speechtokenizer/metrics.json`
- `artifacts/smoke_speechtokenizer/predictions.csv`
- `artifacts/smoke_speechtokenizer/group_metrics.csv`
- `artifacts/smoke_speechtokenizer/privacy_report.json`
- `artifacts/smoke_speechtokenizer/resolved_config.yaml`
- `artifacts/smoke_speechtokenizer/train_log.jsonl`
- `artifacts/smoke_speechtokenizer/infer_sample_0001.json`
- `artifacts/followup/command_log.jsonl`
- `artifacts/followup/loop_state.json`
- `artifacts/followup/speechtokenizer_encode_check.json`

`artifacts/smoke/` was not overwritten by this follow-up loop.
