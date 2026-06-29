# EchoLock Run Report

## Status

Smoke/demo engineering acceptance and the real SpeechTokenizer acoustic-token follow-up loop completed on remote host `bh` on 2026-06-09.

All commands were run inside `<PROJECT_ROOT>` with project-local home/cache/tool paths:

```bash
PROJECT=<PROJECT_ROOT>
HOME=$PROJECT/.home
XDG_CACHE_HOME=$PROJECT/.cache
UV_CACHE_DIR=$PROJECT/.uv-cache
UV_TOOL_DIR=$PROJECT/.uv-tools
UV_PYTHON_INSTALL_DIR=$PROJECT/.uv-python
PATH=$PROJECT/.uv-bin:$PATH
```

Only synthetic smoke data was used. No third-party benchmark dataset was downloaded.

## UV Environment

- uv path: `.uv-bin/uv`
- uv environment: `.uv-venv/`
- Python in uv env: `Python 3.10.12`
- Active torch pair after SpeechTokenizer integration: `torch==2.11.0+cpu`, `torchaudio==2.11.0+cpu`
- `speechtokenizer==1.0.1`
- Additional runtime packages installed for SpeechTokenizer import: `beartype`, `tensorboard`

The earlier `torchaudio==2.11.0` PyPI wheel was CUDA-linked and failed with missing `libcudart.so.13`; it was replaced with the matching CPU wheel from the PyTorch CPU index.

## Fallback Smoke Results

The original fallback smoke run remains under `artifacts/smoke/` and was not overwritten. It used `privacy_proxy_tokenizer` and produced:

```json
{
  "f1": 0.5714285714285714,
  "accuracy": 0.7,
  "eer": 0.04999999999999999,
  "auc": 0.9400000000000001,
  "worst_group_eer": 0.05555555555555558,
  "num_samples": 20
}
```

## SpeechTokenizer Weights

Requested real weights are present:

- `weights/speechtokenizer_hubert_avg/config.json` (906 bytes)
- `weights/speechtokenizer_hubert_avg/SpeechTokenizer.pt` (481906997 bytes)

Remote `hf_hub_download` failed because the remote host could not reach Hugging Face (`[Errno 101] Network is unreachable`). The same HF resource was streamed from the local terminal through `ssh` into the remote project. The source URL `https://huggingface.co/fnlp/SpeechTokenizer/resolve/main/speechtokenizer_hubert_avg/...` redirects to `OpenMOSS-Team/SpeechTokenizer`.

## SpeechTokenizer Encode Check

Independent verification wrote `artifacts/followup/speechtokenizer_encode_check.json`:

```json
{
  "raw_codes_shape_qbt_or_bqt": [
    8,
    1,
    20
  ],
  "normalised_codes_shape_bqt": [
    1,
    8,
    20
  ],
  "semantic_shape_bqt": [
    1,
    1,
    20
  ],
  "acoustic_shape_bqt": [
    1,
    7,
    20
  ],
  "frontend_tokens_shape_bqt": [
    1,
    7,
    20
  ],
  "acoustic_equals_wrapper_prefix": true
}
```

The official model returned raw codes shaped `[8,1,20]`. EchoLock normalized to `[1,8,20]`, discarded `codes[:, :1, :]`, and kept acoustic `codes[:, 1:, :]` as `[1,7,20]`.

## SpeechTokenizer Commands Passed

```bash
python artifacts/followup/verify_speechtokenizer_encode.py
python -m compileall -q echolock scripts tests artifacts/followup/verify_speechtokenizer_encode.py
python -m pytest -q
python -m echolock.train --config configs/smoke_speechtokenizer.yaml
python -m echolock.eval --config configs/smoke_speechtokenizer.yaml --checkpoint artifacts/smoke_speechtokenizer/checkpoint.pt --manifest data/smoke/eval.csv --out artifacts/smoke_speechtokenizer
python -m echolock.infer --checkpoint artifacts/smoke_speechtokenizer/checkpoint.pt --audio data/smoke/wav/sample_0001.wav --json | tee artifacts/smoke_speechtokenizer/infer_sample_0001.json
```

Pytest result after real weights were present: `12 passed, 4 warnings`.

## SpeechTokenizer Metrics

From `artifacts/smoke_speechtokenizer/metrics.json`:

```json
{
  "f1": 0.0,
  "acc": 0.5,
  "accuracy": 0.5,
  "eer": 0.4,
  "auc": 0.61,
  "threshold_eer": 0.4741617441177368,
  "threshold": 0.5,
  "num_samples": 20,
  "worst_group_eer": 0.4222222222222222
}
```

These are synthetic one-epoch smoke metrics only, not benchmark claims.

## SpeechTokenizer Inference Summary

`artifacts/smoke_speechtokenizer/infer_sample_0001.json`:

```json
{
  "audio": "data/smoke/wav/sample_0001.wav",
  "label": "bonafide",
  "prob_spoof": 0.4791688024997711,
  "prob_bonafide": 0.5208311975002289,
  "threshold": 0.5,
  "frontend": "speechtokenizer",
  "privacy_flags": {
    "semantic_token_discarded": true,
    "raw_audio_persisted": false,
    "transcript_used": false,
    "frontend": "speechtokenizer",
    "acoustic_rvq_layers": 7,
    "warning": null,
    "speech_tokenizer_checkpoint": "SpeechTokenizer.pt"
  },
  "backend": {
    "sequence_backend": "fallback_bigru",
    "dual_branch": true
  }
}
```

## Privacy Report

`artifacts/smoke_speechtokenizer/privacy_report.json` reports:

```json
{
  "cache_dir": "artifacts/smoke_speechtokenizer/token_cache",
  "files_checked": 0,
  "cache_files_found": 0,
  "raw_audio_persisted": false,
  "semantic_token_discarded": true,
  "transcript_used": false,
  "token_cache_contains_waveform": false,
  "issues": [],
  "status": "pass"
}
```

The SpeechTokenizer inference flags include `frontend: speechtokenizer`, `semantic_token_discarded: true`, `raw_audio_persisted: false`, `acoustic_rvq_layers: 7`, and `warning: null`.

## Artifacts

Created or refreshed under `artifacts/smoke_speechtokenizer/`:

- `checkpoint.pt`
- `metrics.json`
- `predictions.csv`
- `group_metrics.csv`
- `privacy_report.json`
- `resolved_config.yaml`
- `train_log.jsonl`
- `infer_sample_0001.json`

Follow-up logs and verification files:

- `artifacts/followup/loop_state.json`
- `artifacts/followup/loop_report.md`
- `artifacts/followup/command_log.jsonl`
- `artifacts/followup/verify_speechtokenizer_encode.py`
- `artifacts/followup/speechtokenizer_encode_check.json`

## Remaining Limitations

- Metrics are from synthetic smoke data only.
- Optional GPU Mamba / `mamba_ssm` was not installed; the sequence backend remains `fallback_bigru`.
- ASVspoof protocol wiring and real licensed dataset experiments remain future work.
- CVoiceFake download remains disabled unless `ECHOLOCK_ALLOW_BIG_DOWNLOAD=1` is explicitly set after license/storage review.
