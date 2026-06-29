# EchoLock Overnight Real-Data Training Report

**Date**: 2026-06-09/10  
**Run ID**: overnight_20260609_1600  
**Status**: COMPLETE

---

## 1. GPU Selection

GPU 4 (NVIDIA A100-SXM4-80GB) was selected based on 5 consecutive samples:

| Sample | GPU 0 | GPU 1 | GPU 2 | GPU 3 | GPU 4 | GPU 5 | GPU 6 | GPU 7 |
|--------|-------|-------|-------|-------|-------|-------|-------|-------|
| 1 | 78441 MiB / 0% | 78441 MiB / 0% | 19175 MiB / 0% | 3519 MiB / 0% | **4 MiB / 0%** | 4 MiB / 0% | 32563 MiB / 96% | 32567 MiB / 98% |
| 2 | 78441 MiB / 0% | 78441 MiB / 0% | 19175 MiB / 0% | 3519 MiB / 0% | **4 MiB / 0%** | 4 MiB / 0% | 32565 MiB / 96% | 32569 MiB / 96% |
| 3 | 78441 MiB / 0% | 78441 MiB / 0% | 19175 MiB / 0% | 3519 MiB / 0% | **4 MiB / 0%** | 4 MiB / 0% | 32565 MiB / 96% | 32569 MiB / 96% |
| 4 | 78441 MiB / 0% | 78441 MiB / 0% | 19175 MiB / 0% | 3519 MiB / 0% | **4 MiB / 0%** | 4 MiB / 0% | 32563 MiB / 87% | 32569 MiB / 85% |
| 5 | 78441 MiB / 0% | 78441 MiB / 0% | 19175 MiB / 0% | 3519 MiB / 0% | **4 MiB / 0%** | 4 MiB / 0% | 32565 MiB / 97% | 32571 MiB / 97% |

GPU 4 and GPU 5 consistently showed 4 MiB memory usage and 0% utilization. GPU 4 was selected. No existing compute processes were present.

---

## 2. Environment

- **PyTorch**: 2.7.1+cu126
- **CUDA**: 12.6
- **mamba_ssm**: 2.3.2.post1
- **pyarrow**: 24.0.0
- **pandas**: 2.3.3
- **soundfile**: 0.14.0
- **SpeechTokenizer weights**: weights/speechtokenizer_hubert_avg/{config.json, SpeechTokenizer.pt}
- **Python**: 3.10 (via .uv-venv-gpu)

---

## 3. CVoiceFake Small Training

### 3.1 Subset

Balanced subset generated from CVoiceFake small (138,136 total):

| Split | Total | Bonafide | Spoof |
|-------|-------|----------|-------|
| train | 8,000 | 4,000 | 4,000 |
| dev | 1,600 | 800 | 800 |
| eval | 1,600 | 800 | 800 |

Languages: de, zh, en, it, fr  
Attacks: multiband_melgan, style_melgan, parallel_wavegan, griffin_lim, world (spoof); none (bonafide)

### 3.2 Training Config

- frontend: speechtokenizer, strict=true, discard_semantic=true, num_codebooks=7, num_bins=1024
- model: embed_dim=16, hidden_dim=64, num_layers=1, dropout=0.1
- train: epochs=2, lr=0.001, batch_size=4, device=cuda
- sequence_backend: mamba_ssm (verified in checkpoint)
- frontend_name: speechtokenizer (verified in checkpoint)

### 3.3 Checkpoint

- Path: artifacts/overnight_20260609_1600/cvoicefake_mamba_subset/checkpoint.pt
- sequence_backend: mamba_ssm
- frontend_name: speechtokenizer

### 3.4 Evaluation Results

| Metric | Value |
|--------|-------|
| accuracy | 0.8875 |
| f1 | 0.8852 |
| eer | 0.1188 |
| auc | 0.9464 |
| num_samples | 1600 |
| worst_group_eer | 0.1188 |

### 3.5 Inference Samples

Path: artifacts/overnight_20260609_1600/batch_infer/cvoicefake_eval_samples.jsonl  
10 samples (5 bonafide, 5 spoof), all predictions correct.

---

## 4. ASVspoof Large Subset

### 4.1 Subset

Expanded from original subset (160+60+80 per label to 1000+200+300 per label):

| Split | Total | Bonafide | Spoof |
|-------|-------|----------|-------|
| train | 2,000 | 1,000 | 1,000 |
| dev | 400 | 200 | 200 |
| eval | 600 | 300 | 300 |

### 4.2 Training Config

Same as CVoiceFake except:
- data: ASVspoof real_protocol_subset_large manifests
- cache_dir: token_cache_asvspoof_large

### 4.3 Checkpoint

- Path: artifacts/overnight_20260609_1600/asvspoof_larger_subset/checkpoint.pt
- sequence_backend: mamba_ssm
- frontend_name: speechtokenizer

### 4.4 Evaluation Results

| Metric | Value |
|--------|-------|
| accuracy | 0.8200 |
| f1 | 0.7823 |
| eer | 0.1433 |
| auc | 0.9200 |
| num_samples | 600 |
| worst_group_eer | 0.1433 |

### 4.5 Inference Samples

Path: artifacts/overnight_20260609_1600/batch_infer/asvspoof_eval_samples.jsonl  
10 samples (5 bonafide, 5 spoof), 8/10 correct.

---

## 5. Errors and Fixes

1. **pytest test_model_shapes.py failure**: mamba_ssm selective_scan_cuda requires CUDA tensors; test runs on CPU. Known limitation, not a bug. Other 8 tests pass.
2. **No other errors encountered.** All training, eval, and inference completed successfully.

---

## 6. Compliance Statement

- No processes were killed.
- Only GPU 4 (confirmed idle via 5 samples) was used.
- No non-idle GPUs were preempted.
- .secrets/ directory was not committed to git (verified in .gitignore).
- Token was not printed or stored in any committed file.
- Existing artifacts (real_protocol_gpu/) were not overwritten.
- All new experiments written to artifacts/overnight_20260609_1600/.

---

## 7. Artifact Paths

- CVoiceFake checkpoint: artifacts/overnight_20260609_1600/cvoicefake_mamba_subset/checkpoint.pt
- CVoiceFake eval: artifacts/overnight_20260609_1600/cvoicefake_mamba_subset_eval/
- CVoiceFake inference: artifacts/overnight_20260609_1600/batch_infer/cvoicefake_eval_samples.jsonl
- ASVspoof checkpoint: artifacts/overnight_20260609_1600/asvspoof_larger_subset/checkpoint.pt
- ASVspoof eval: artifacts/overnight_20260609_1600/asvspoof_larger_subset_eval/
- ASVspoof inference: artifacts/overnight_20260609_1600/batch_infer/asvspoof_eval_samples.jsonl
- Logs: artifacts/overnight_20260609_1600/logs/
