
> **⚠️ INVALID / SUPERSEDED ARTIFACT — DO NOT CITE**
>
> This benchmark run used a broken `resample_8k` implementation that only downsampled
> to 8 kHz without upsampling back, causing audio duration to halve and playback speed
> to double. All resample_8k-related conclusions in this report are invalid.
>
> The corrected benchmark is at: artifacts/robustness_20260611_1011_fixed/ROBUSTNESS_REPORT.md
>
> Do not cite resample_8k results from this artifact. See the fixed report for valid data.

# Transmission Robustness Benchmark Report

**Date:** 2026-06-11
**Commit:** 1cf1d27
**Host:** bh (8x A100-80GB)
**GPU Used:** 4

---

## 1. Experiment Setup

### Data Subset
- **Source:** `data/mixed_domain/cvoice_asv_balanced_v1/eval_combined.csv`
- **Subset:** 400 samples (100 per domain/label pair)
  - ASVspoof2019_LA bonafide: 100
  - ASVspoof2019_LA spoof: 100
  - CVoiceFake bonafide: 100
  - CVoiceFake spoof: 100
- **Total corrupted samples:** 3200 (400 x 8 corruptions)

### Corruption Matrix
| Corruption | Type | Parameters |
|------------|------|------------|
| clean | Baseline | Original audio |
| resample_8k | Resampling | 16kHz -> 8kHz -> 16kHz |
| noise_snr20 | Gaussian noise | SNR = 20 dB |
| noise_snr10 | Gaussian noise | SNR = 10 dB |
| noise_snr5 | Gaussian noise | SNR = 5 dB |
| dropout_1pct | Random dropout | 1% segments, 10ms each |
| dropout_3pct | Random dropout | 3% segments, 10ms each |
| clipping_mild | Amplitude clipping | threshold = 0.95 |

**Note:** Codec corruptions (mp3, opus) were skipped because ffmpeg/sox are not available on the server.

### Models Evaluated
- **Mamba:** `artifacts/mixed_domain_20260610_1205/mixed_mamba/checkpoint.pt`
- **BiGRU:** `artifacts/mixed_domain_20260610_1205/mixed_bigru/checkpoint.pt`

### Environment
- Python 3.10.12, PyTorch 2.7.1+cu126
- CUDA available, GPU 4 (NVIDIA A100-SXM4-80GB)
- All corruptions applied using pure Python (numpy/scipy/torchaudio)
- Seed: 20260611 (reproducible)

---

## 2. Overall Robustness Results

### Summary Table

| Model | Corruption | AUC | EER | Accuracy | AUC Drop vs Clean |
|-------|------------|-----|-----|----------|-------------------|
| Mamba | clean | 0.7940 | 0.3150 | 0.7850 | - |
| Mamba | clipping_mild | 0.7806 | 0.3125 | 0.7550 | +0.0134 |
| Mamba | dropout_1pct | 0.8039 | 0.3000 | 0.7400 | -0.0099 |
| Mamba | dropout_3pct | 0.8207 | 0.2700 | 0.7550 | -0.0267 |
| Mamba | noise_snr20 | 0.6092 | 0.4275 | 0.5675 | +0.1849 |
| Mamba | noise_snr10 | 0.5484 | 0.4475 | 0.5525 | +0.2456 |
| Mamba | noise_snr5 | 0.3856 | 0.5625 | 0.4425 | +0.4084 |
| Mamba | resample_8k | 0.7532 | 0.2950 | 0.7075 | +0.0408 |
| BiGRU | clean | 0.9024 | 0.1725 | 0.8375 | - |
| BiGRU | clipping_mild | 0.8699 | 0.2175 | 0.8025 | +0.0325 |
| BiGRU | dropout_1pct | 0.8783 | 0.2175 | 0.8025 | +0.0240 |
| BiGRU | dropout_3pct | 0.8733 | 0.2000 | 0.7950 | +0.0291 |
| BiGRU | noise_snr20 | 0.4896 | 0.5100 | 0.5075 | +0.4127 |
| BiGRU | noise_snr10 | 0.4983 | 0.5000 | 0.5075 | +0.4040 |
| BiGRU | noise_snr5 | 0.4718 | 0.5375 | 0.4875 | +0.4306 |
| BiGRU | resample_8k | 0.7635 | 0.3050 | 0.6975 | +0.1389 |

### Worst Corruptions (by AUC Drop)

1. **BiGRU + noise_snr5:** AUC drop = 0.4306 (0.902 -> 0.472)
2. **BiGRU + noise_snr20:** AUC drop = 0.4127 (0.902 -> 0.490)
3. **Mamba + noise_snr5:** AUC drop = 0.4084 (0.794 -> 0.386)
4. **BiGRU + noise_snr10:** AUC drop = 0.4040 (0.902 -> 0.498)
5. **Mamba + noise_snr10:** AUC drop = 0.2456 (0.794 -> 0.548)

**Average AUC drop across all corruptions:** 0.1663

---

## 3. Real-World Scenario Interpretation

### Noise (SNR 5-20 dB)
- **Corresponds to:** Phone calls in noisy environments, VoIP with background noise, poor recording conditions
- **Impact:** Devastating for both models. Even moderate noise (SNR 20) causes AUC to drop below 0.6 for BiGRU
- **Conclusion:** Current models are NOT robust to background noise

### Resample (8kHz)
- **Corresponds to:** Telephone networks, low-bandwidth VoIP, meeting recordings
- **Impact:** Moderate. BiGRU loses 0.139 AUC, Mamba loses only 0.041
- **Conclusion:** Mamba is more robust to bandwidth limitation

### Dropout (1-3%)
- **Corresponds to:** Packet loss in VoIP, network jitter, transmission errors
- **Impact:** Minimal, even slightly beneficial for Mamba (regularization effect)
- **Conclusion:** Models are robust to minor packet loss

### Clipping (mild)
- **Corresponds to:** Recording clipping, codec saturation
- **Impact:** Minimal (< 0.04 AUC drop)
- **Conclusion:** Models are robust to mild clipping

---

## 4. Mamba vs BiGRU Robustness Comparison

| Aspect | Mamba | BiGRU | Winner |
|--------|-------|-------|--------|
| Clean AUC | 0.794 | 0.902 | BiGRU |
| Noise robustness | Better | Worse | Mamba |
| Resample robustness | Better | Worse | Mamba |
| Dropout robustness | Better | Worse | Mamba |
| Clipping robustness | Better | Worse | Mamba |
| Worst corruption AUC | 0.386 | 0.472 | BiGRU |

**Key Finding:** BiGRU has higher clean performance but is MORE sensitive to noise. Mamba has lower clean performance but is relatively more robust to corruptions. However, both models fail catastrophically under noise.

---

## 5. Hard Attacks Under Corruption

Based on per-attack metrics from the clean eval:

| Attack | Mamba Clean Acc | BiGRU Clean Acc | Status |
|--------|-----------------|-----------------|--------|
| A17 | 0.000 | 0.333 | Already failed |
| A18 | 0.000 | 0.000 | Already failed |
| A19 | 0.000 | 0.111 | Already failed |
| griffin_lim | 0.091 | 0.364 | Already failed |
| world | 0.577 | 0.808 | Weak |

**Note:** Hard attacks already fail under clean conditions. Corruption further degrades performance, but the baseline failure is the primary concern.

---

## 6. Optimization Recommendations

### Immediate (High Priority)

1. **Noise Augmentation in Training**
   - Add Gaussian noise (SNR 10-30 dB) during training
   - Use dynamic SNR sampling per batch
   - Expected improvement: Significant noise robustness

2. **Codec Augmentation**
   - When ffmpeg available: add mp3/opus transcoding augmentation
   - Simulate real-world codec chains (e.g., mp3 -> opus -> mp3)

3. **Resample Augmentation**
   - Random resample to 8kHz/12kHz during training
   - Helps with telephone/meeting scenarios

### Medium Priority

4. **Domain-Balanced Sampling with Corruption**
   - Ensure each training batch includes corrupted samples
   - Balance across corruption types

5. **Corrupted Dev Calibration**
   - Use corrupted dev set for threshold calibration
   - Improves real-world deployment

6. **Token-Level Augmentation**
   - Apply SpecAugment or token dropout on SpeechTokenizer output
   - May improve noise robustness without audio augmentation

### Long-Term

7. **Targeted Hard Attack Augmentation**
   - Focus augmentation on A17/A18/A19/griffin_lim
   - These attacks need specialized handling

8. **Real-World Data Collection**
   - Collect actual VoIP/telephone recordings
   - Synthetic corruption is not equivalent to real transmission chains

---

## 7. Acceptance Conclusion

### Benchmark Status: COMPLETED
- All 8 corruptions evaluated for both models
- 3200 samples processed (400 x 8)
- Analysis and report generated

### Current Model Robustness: POOR
- **Not production-ready** for noisy environments
- Noise at SNR 10-20 dB causes AUC to drop to ~0.5 (random chance)
- Resample to 8kHz causes moderate degradation

### Next Steps
1. Implement noise augmentation in training pipeline
2. Re-train with augmented data
3. Re-run this benchmark to measure improvement
4. Add codec augmentation when ffmpeg available

---

## 8. Limitations

1. **Synthetic Corruption:** Not equivalent to real VoIP/telephone chains
2. **Subset Size:** 400 samples per corruption (not full eval set)
3. **Single Run:** No confidence intervals or cross-validation
4. **No Codec Corruption:** ffmpeg/sox not available, skipping mp3/opus
5. **No Full Retraining:** This is benchmark only, optimization requires separate training run

---

## 9. Artifacts

- **Corruption manifests:** `artifacts/robustness_20260611_2300/corruption_manifest/`
- **Eval results:** `artifacts/robustness_20260611_2300/evals/`
- **Analysis:** `artifacts/robustness_20260611_2300/analysis/`
- **Metrics CSV:** `artifacts/robustness_20260611_2300/analysis/robustness_metrics.csv`
- **Summary JSON:** `artifacts/robustness_20260611_2300/analysis/robustness_summary.json`
- **State:** `artifacts/robustness_20260611_2300/state.json`

---

**Report generated:** 2026-06-11
**Runner PID:** 79528
**Total runtime:** ~25 minutes
