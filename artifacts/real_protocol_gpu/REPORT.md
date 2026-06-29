# Real Protocol GPU Follow-up Report

Date: 2026-06-09
Remote project: `<PROJECT_ROOT>`
GPU target: `CUDA_VISIBLE_DEVICES=4`

## Environment

- GPU env: `.uv-venv-gpu`
- Runtime helper: `artifacts/real_protocol_gpu/env.sh`
- Torch/CUDA: `torch==2.7.1+cu126`, CUDA 12.6 runtime
- Mamba backend: verified with `mamba_ssm`; checkpoint records `sequence_backend=mamba_ssm`
- SpeechTokenizer weights: `weights/speechtokenizer_hubert_avg/{config.json,SpeechTokenizer.pt}`
- Downloads were performed directly on the remote host. The local machine was not used as a data relay.

## ASVspoof 2019 LA HF Data

Source entry: `Bisher/ASVspoof_2019_LA` via `hf-mirror.com` because direct `huggingface.co:443` timed out on the remote host.
No HF token was needed for the mirror path.

Downloaded and size-verified parquet files:

- `data/asvspoof_hf/parquet/train-00000-of-00001.parquet` - 1,586,086,073 bytes
- `data/asvspoof_hf/parquet/validation-00000-of-00001.parquet` - 1,575,535,827 bytes
- `data/asvspoof_hf/parquet/test-00000-of-00001.parquet` - 4,381,501,164 bytes

Exporter:

- `scripts/export_asvspoof_hf_subset.py`
- Uses official parquet fields: `audio.bytes`, `audio_file_name`, `system_id`, `key`
- Fixed during this run: switched column detection to `schema_arrow.names` for nested `audio` struct; added `--splits` support.

Exported real-protocol balanced subset:

- `data/asvspoof_hf/real_protocol_subset/train.csv`: 320 rows, 160 bonafide / 160 spoof
- `data/asvspoof_hf/real_protocol_subset/dev.csv`: 120 rows, 60 bonafide / 60 spoof
- `data/asvspoof_hf/real_protocol_subset/eval.csv`: 160 rows, 80 bonafide / 80 spoof
- Audio files: `data/asvspoof_hf/real_protocol_subset/audio/{train,dev,eval}`

Training config:

- `configs/real_asvspoof_gpu.yaml`
- Output: `artifacts/real_protocol_gpu/asvspoof_mamba_subset`
- Strict SpeechTokenizer frontend, 7 acoustic RVQ layers, semantic token discarded, Mamba backend, GPU 4.

Training result on dev subset:

```json
{"epoch": 1, "f1": 0.9743589743589743, "acc": 0.975, "accuracy": 0.975, "eer": 0.0, "auc": 1.0, "threshold_eer": 0.4899919927120209, "threshold": 0.5, "num_samples": 120}
```

Checkpoint verification:

- `sequence_backend`: `mamba_ssm`
- `frontend_name`: `speechtokenizer`
- Checkpoint: `artifacts/real_protocol_gpu/asvspoof_mamba_subset/checkpoint.pt`

Eval result on held-out ASVspoof eval subset:

```json
{"f1": 0.7218045112781954, "acc": 0.76875, "accuracy": 0.76875, "eer": 0.14375000000000002, "auc": 0.9048437500000001, "threshold_eer": 0.4733896255493164, "threshold": 0.5, "num_samples": 160, "worst_group_eer": 0.14375000000000002}
```

Eval artifacts:

- `artifacts/real_protocol_gpu/asvspoof_mamba_subset_eval/metrics.json`
- `artifacts/real_protocol_gpu/asvspoof_mamba_subset_eval/predictions.csv`
- `artifacts/real_protocol_gpu/asvspoof_mamba_subset_eval/group_metrics.csv`

Single-audio inference artifact:

- `artifacts/real_protocol_gpu/asvspoof_mamba_subset/infer_eval_first.json`
- Result: `label=spoof`, `prob_spoof=0.5079453587532043`, backend `mamba_ssm`, frontend `speechtokenizer`.

## CVoiceFake Small

Source entry: Zenodo record `11124319`, `CVoiceFake_small.tar.gz`.

Downloaded and verified:

- `data/cvoicefake_small/raw/CVoiceFake_small.tar.gz`
- Size: 4,516,986,503 bytes
- MD5: `8052391a7bec9052976d4aefa1530c92`
- Download elapsed: 320.87 seconds

Extraction:

- Safety check: 138,172 tar entries, no absolute or `..` paths.
- Extracted root: `data/cvoicefake_small/extracted/CVoiceFake_small`

Manifest preparation:

- Script: `scripts/prepare_cvoicefake_small_manifest.py`
- Fixed during this run: ignored top-level `CVoiceFake*` path component so the word `fake` does not mislabel Bonafide files.
- Output root: `data/cvoicefake_small/manifests`

Prepared manifests:

- Total audio rows: 138,136
- Labels: spoof 114,592 / bonafide 23,544
- `train.csv`: 110,509 rows, spoof 91,674 / bonafide 18,835
- `dev.csv`: 13,813 rows, spoof 11,459 / bonafide 2,354
- `eval.csv`: 13,814 rows, spoof 11,459 / bonafide 2,355
- Languages: de 43,315 / zh 25,877 / en 25,753 / it 21,917 / fr 21,274
- Attacks: none 23,544 / multiband_melgan 23,236 / parallel_wavegan 23,222 / style_melgan 23,211 / griffin_lim 23,096 / world 21,827

Audio readability spot-check:

- Bonafide sample read OK at 16 kHz: `common_voice_it_38398383.mp3`
- Spoof sample read OK at 16 kHz: `common_voice_zh-CN_36855218_Gen.mp3`

## Scripts Added Or Updated

- `artifacts/real_protocol_gpu/env.sh`
- `scripts/download_real_protocol_resources.py`
- `scripts/export_asvspoof_hf_subset.py`
- `scripts/prepare_cvoicefake_small_manifest.py`
- `configs/real_asvspoof_gpu.yaml`

## Remaining Notes

- ASVspoof has been trained/evaluated on a real balanced subset, not full 121k-row training. Full training is now unblocked by data availability but will be a longer resource run.
- CVoiceFake small is downloaded, verified, extracted, and manifest-prepared. A CVoiceFake training run was not started in this pass; manifests are ready for a follow-up training config.
- Direct `huggingface.co` from the remote timed out; `hf-mirror.com` worked. No HF token is currently needed for the path used.
