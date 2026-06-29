# BiGRU Noise Augmentation Experiment Report

**Date:** 2026-06-11
**Commit:** see Provenance below
**Host:** training-host (8x A100-80GB)
**GPU Used:** 4

---

## Provenance

| Field | Commit | Description |
|-------|--------|-------------|
| Run base commit | 5ec5990 | Clean baseline before noise augmentation code |
| Experiment commit | c57035d | Noise augmentation code, config, and initial artifact |
| Provenance update | a549c80 | Fix provenance hash references |
| This cleanup commit | this commit | Report corrections, seed cleanup, provenance clarity |

Corruption manifests and corrupted audio were reused from
`artifacts/robustness_20260611_1011_fixed/` to ensure baseline and noise-aug
models are evaluated on identical 400-sample corruption sets.

---

## 1. Experiment Setup

### Motivation
The fixed robustness benchmark (`artifacts/robustness_20260611_1011_fixed/`) showed that Gaussian noise was the dominant transmission robustness weakness for BiGRU:
- `noise_snr20`: AUC = 0.4617 (drop 0.4342 from clean)
- `noise_snr10`: AUC = 0.4723 (drop 0.4236)
- `noise_snr5`: AUC = 0.5120 (drop 0.3839)

This experiment adds noise augmentation during training to improve robustness.

### Configuration
- **Base config:** `configs/experiments/mixed_domain_bigru_2s.yaml`
- **New config:** `configs/experiments/mixed_domain_bigru_2s_noise_aug.yaml`
- **Sequence backend:** `fallback_bigru` (BiGRU)
- **Frontend:** SpeechTokenizer strict (7 codebooks, 1024 bins)
- **Max seconds:** 2.0
- **Sampler:** `domain_label_balanced`
- **Batch size:** 4
- **Epochs:** 2
- **Noise augmentation:**
  - `enabled: true`
  - `probability: 0.5`
  - `snr_db_choices: [5, 10, 20, 30]`
  - Top-level `seed: 20260611` controls all RNG (reproducible with `num_workers: 0`)
  - **Effective probability:** The `augment_waveform` gate (p=0.5) runs first;
    `noise_augment.probability` (0.5) is evaluated only when the gate fires.
    So the actual per-sample chance of receiving specified-SNR noise is ~25%,
    not 50%. Other augmentations (random gain, original add_noise 18-35 dB,
    time mask) also apply within the p=0.5 gate.
- **Augmentation applied to:** train split only (dev/eval not augmented)

### Data Scale
| Split | Samples |
|-------|---------|
| train | 6,000 |
| dev | 1,200 |
| eval_combined | 1,400 |

---

## 2. GPU Preflight

5 consecutive `nvidia-smi` samples saved to `preflight_gpu_samples.txt`.

| Sample | GPU 0 | GPU 1 | GPU 2 | GPU 3 | GPU 4 | GPU 5 | GPU 6 | GPU 7 |
|--------|-------|-------|-------|-------|-------|-------|-------|-------|
| 1 | 78441M | 78441M | 36343M | 423M | **4M** | **4M** | 52387M | 52381M |
| 2 | 78441M | 78441M | 36343M | 423M | **4M** | **4M** | 37175M | 37093M |
| 3 | 78441M | 78441M | 36343M | 423M | **4M** | **4M** | 52407M | 52381M |
| 4 | 78441M | 78441M | 36343M | 423M | **4M** | **4M** | 52407M | 52381M |
| 5 | 78441M | 78441M | 36343M | 423M | **4M** | **4M** | 52409M | 52381M |

**Selected:** GPU 4 (4 MiB used, effectively idle)

---

## 3. Training

- **Started:** 2026-06-11T11:33:45+00:00
- **Completed:** 2026-06-11T11:58:27+00:00
- **Duration:** ~25 minutes (2 epochs)
- **Speed:** ~2.0 it/s

### Dev Metrics per Epoch

| Epoch | AUC | Accuracy | EER | F1 |
|-------|-----|----------|-----|-----|
| 1 | 0.9197 | 0.8058 | 0.1700 | 0.8158 |
| 2 | 0.9505 | 0.8867 | 0.1375 | 0.8777 |

---

## 4. Results: New vs Baseline BiGRU

### Clean + Corruption Robustness

| Corruption | Baseline AUC | Noise-Aug AUC | Δ AUC | Baseline EER | Noise-Aug EER | Baseline Acc | Noise-Aug Acc |
|------------|-------------|---------------|-------|-------------|---------------|-------------|---------------|
| **clean** | 0.8959 | 0.8813 | -0.0146 | 0.1850 | 0.1900 | 0.8500 | 0.8325 |
| **noise_snr20** | 0.4617 | 0.7954 | **+0.3337** | 0.5300 | 0.2850 | 0.5150 | 0.7275 |
| **noise_snr10** | 0.4723 | 0.8246 | **+0.3523** | 0.5275 | 0.2675 | 0.4525 | 0.7450 |
| **noise_snr5** | 0.5120 | 0.7817 | **+0.2697** | 0.5300 | 0.2950 | 0.4900 | 0.7025 |
| resample_8k | 0.8255 | 0.8552 | +0.0297 | 0.2275 | 0.2075 | 0.7700 | 0.8075 |
| dropout_1pct | 0.8792 | 0.8837 | +0.0045 | 0.2175 | 0.1750 | 0.8100 | 0.8300 |
| dropout_3pct | 0.8768 | 0.8857 | +0.0089 | 0.1925 | 0.1750 | 0.8000 | 0.8400 |
| clipping_mild | 0.8700 | 0.8831 | +0.0131 | 0.2150 | 0.1900 | 0.8125 | 0.8300 |

### Key Findings

1. **Noise robustness dramatically improved:**
   - `noise_snr20`: AUC 0.4617 -> 0.7954 (+0.3337)
   - `noise_snr10`: AUC 0.4723 -> 0.8246 (+0.3523)
   - `noise_snr5`: AUC 0.5120 -> 0.7817 (+0.2697)
   - Noise was previously near-random (AUC ~0.5); now well above chance.

2. **Clean performance slightly reduced:**
   - Clean AUC: 0.8959 -> 0.8813 (-0.0146, -1.6%)
   - Clean Accuracy: 0.8500 -> 0.8325 (-0.0175, -2.1%)
   - This is a minor tradeoff for the massive noise robustness gain.

3. **Other corruptions also improved or maintained:**
   - `resample_8k`: +0.0297 AUC improvement
   - `dropout_1pct/3pct`: +0.0045/+0.0089 AUC improvement
   - `clipping_mild`: +0.0131 AUC improvement

4. **Noise augmentation acts as regularization:** The model trained with noise augmentation generalizes better across all corruption types.

---

## 5. Residual Risks

1. **Clean AUC is still below 0.90:** The noise-aug model (0.8813) is slightly below the baseline (0.8959). Further tuning (lower noise probability, higher SNR range) could recover this.

2. **Noise AUC plateau at ~0.78-0.82:** Even with augmentation, noise_snr5/snr20 are still below 0.80 AUC. More aggressive augmentation or more epochs may help.

3. **Hard attacks unsolved:** A17/A18/A19, griffin_lim, world remain weak regardless of noise augmentation (this experiment does not address them).

4. **Only 2 epochs:** More training may improve convergence. The loss was still decreasing at epoch 2.

5. **Single seed:** Results are for seed 20260611 only. Cross-seed validation would increase confidence.
6. **Augmentation probability nuance:** Only ~25% of training samples received specified-SNR noise ([5,10,20,30] dB).
   The remaining ~75% of non-skipped samples got random gain + optional original add_noise (18-35 dB) + optional time mask.
   More aggressive noise injection (e.g., `augment_waveform.p=0.8, noise_augment.probability=0.8`) may further improve noise robustness.

---

## 6. Next Steps

1. **Extended training:** Run 5-10 epochs with noise augmentation to check if further improvement is possible.
2. **Augmentation tuning:** Try lower noise probability (0.3) or wider SNR range (e.g., [0, 5, 10, 15, 20, 30]).
3. **Combined augmentation:** Add channel simulation (reverberation, codec distortion) alongside noise.
4. **Hard attack investigation:** Focus on A17/A18/A19 and vocoder-based attacks.
5. **Cross-seed validation:** Run with 2-3 different seeds to verify stability.

---

## 7. Artifacts

| Artifact | Path |
|----------|------|
| Config | `configs/experiments/mixed_domain_bigru_2s_noise_aug.yaml` |
| Checkpoint | `artifacts/noise_aug_bigru_20260611/mixed_bigru_noise_aug/checkpoint.pt` |
| State | `artifacts/noise_aug_bigru_20260611/state.json` |
| GPU Preflight | `artifacts/noise_aug_bigru_20260611/preflight_gpu_samples.txt` |
| New model evals | `artifacts/noise_aug_bigru_20260611/evals/all_metrics.json` |
| Baseline evals | `artifacts/noise_aug_bigru_20260611/evals_baseline/all_metrics.json` |
| Training log | `artifacts/noise_aug_bigru_20260611/logs/train.log` |
| Train log JSONL | `artifacts/noise_aug_bigru_20260611/mixed_bigru_noise_aug/train_log.jsonl` |
| Runner script | `scripts/run_noise_aug_train.sh` |
| Single model eval | `scripts/run_single_model_eval.py` |
| Test | `tests/test_noise_augment.py` |
