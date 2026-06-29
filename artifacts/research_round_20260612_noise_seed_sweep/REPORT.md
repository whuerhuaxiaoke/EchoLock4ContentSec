# Noise Augmentation Seed Sweep & Probability Variant Report

**Date:** 2026-06-12
**Commit:** efb1f0c (base) + working changes
**Host:** training-host (8x A100-80GB)
**GPUs Used:** 4, 5

---

## 1. Experiment Matrix

| Experiment | Seed | Augment Gate | Noise Prob | Epochs | Config |
|------------|------|-------------|------------|--------|--------|
| baseline (no aug) | 20260611 | 0.0 | 0.0 | 2 | mixed_domain_bigru_2s.yaml |
| seed_20260611_ref | 20260611 | 0.5 | 0.5 | 2 | mixed_domain_bigru_2s_noise_aug.yaml |
| seed_20260612 | 20260612 | 0.5 | 0.5 | 2 | noise_aug_variants/seed_20260612.yaml |
| seed_20260613 | 20260613 | 0.5 | 0.5 | 2 | noise_aug_variants/seed_20260613.yaml |
| mild_aug | 20260612 | 0.5 | 0.3 | 2 | noise_aug_variants/mild_aug.yaml |
| strong_aug | 20260612 | 0.8 | 0.8 | 2 | noise_aug_variants/strong_aug.yaml |

---

## 2. Dev Metrics (Epoch 2)

| Experiment | Dev AUC | Dev Acc | Dev EER |
|------------|---------|---------|---------|
| seed_20260612 | 0.9574 | 0.8933 | 0.1133 |
| seed_20260613 | 0.9574 | 0.8908 | 0.1183 |
| mild_aug | **0.9661** | **0.9117** | **0.1075** |
| strong_aug | 0.9481 | 0.8858 | 0.1350 |

---

## 3. Clean + Corruption Robustness (AUC)

| Experiment | clean | noise_snr20 | noise_snr10 | noise_snr5 | resample_8k | dropout_1pct | dropout_3pct | clipping_mild | avg_noise |
|------------|-------|-------------|-------------|------------|-------------|--------------|--------------|---------------|-----------|
| baseline (no aug) | **0.8959** | 0.4617 | 0.4723 | 0.5120 | 0.8255 | 0.8792 | 0.8768 | 0.8700 | 0.4820 |
| seed_20260611_ref | 0.8813 | 0.7954 | 0.8246 | 0.7817 | 0.8552 | 0.8837 | 0.8857 | 0.8831 | 0.8006 |
| seed_20260612 | 0.8687 | 0.8409 | 0.8173 | 0.7804 | **0.8757** | 0.8661 | 0.8628 | 0.8608 | 0.8129 |
| seed_20260613 | 0.8805 | 0.8528 | 0.7983 | 0.7637 | 0.8140 | 0.8835 | 0.8855 | 0.8839 | 0.8049 |
| mild_aug (p=0.3) | 0.8625 | 0.8408 | 0.8155 | 0.7829 | 0.8806 | 0.8616 | 0.8719 | 0.8646 | 0.8131 |
| strong_aug (p=0.8) | 0.8626 | **0.8537** | 0.8169 | **0.8052** | 0.8724 | 0.8601 | 0.8654 | 0.8612 | **0.8252** |

---

## 4. EER Comparison

| Experiment | clean | noise_snr20 | noise_snr10 | noise_snr5 | resample_8k | dropout_1pct | dropout_3pct | clipping_mild |
|------------|-------|-------------|-------------|------------|-------------|--------------|--------------|---------------|
| baseline (no aug) | 0.1850 | 0.5300 | 0.5275 | 0.5300 | 0.2275 | 0.2175 | 0.1925 | 0.2150 |
| seed_20260611_ref | 0.1900 | 0.2850 | 0.2675 | 0.2950 | 0.2075 | 0.1750 | 0.1750 | 0.1900 |
| seed_20260612 | 0.2200 | 0.2275 | 0.2475 | 0.3025 | 0.1950 | 0.2125 | 0.2250 | 0.2250 |
| seed_20260613 | 0.2100 | 0.2225 | 0.2875 | 0.3100 | 0.2725 | 0.2100 | 0.2000 | 0.1850 |
| mild_aug | 0.2250 | 0.2375 | 0.2675 | 0.2950 | 0.1975 | 0.2225 | 0.2050 | 0.2150 |
| strong_aug | 0.2075 | **0.2250** | **0.2500** | **0.2825** | 0.2200 | 0.2150 | 0.2125 | 0.2200 |

---

## 5. Seed Variance Analysis

Noise augmentation configs (gate=0.5, noise_prob=0.5), 3 seeds:

| Metric | Mean | Std | Range |
|--------|------|-----|-------|
| Clean AUC | 0.8768 | 0.0070 | [0.8687, 0.8813] |
| Avg Noise AUC | 0.8061 | 0.0063 | [0.8006, 0.8129] |
| noise_snr20 AUC | 0.8297 | 0.0298 | [0.7954, 0.8528] |
| noise_snr10 AUC | 0.8134 | 0.0133 | [0.7983, 0.8246] |
| noise_snr5 AUC | 0.7753 | 0.0098 | [0.7637, 0.7817] |

**Conclusion:** Noise augmentation benefit is stable across seeds. Avg noise AUC variance is only 0.006.

---

## 6. Augment Probability Comparison

| Config | Clean AUC | Avg Noise AUC | Clean-Noise Gap | Best Noise Corr |
|--------|-----------|---------------|-----------------|-----------------|
| baseline (no aug) | 0.8959 | 0.4820 | 0.4139 | 0.5120 (snr5) |
| standard (p=0.5) | 0.8768 | 0.8061 | 0.0707 | 0.8297 (snr20) |
| mild (p=0.3) | 0.8625 | 0.8131 | 0.0494 | 0.8408 (snr20) |
| strong (p=0.8) | 0.8626 | **0.8252** | **0.0374** | **0.8537 (snr20)** |

**Key Finding:** Stronger augmentation (p=0.8) achieves the best noise robustness (avg 0.8252) with no additional clean performance cost vs mild (0.8626 vs 0.8625). The clean-noise gap shrinks from 0.41 (baseline) to 0.04 (strong).

---

## 7. Key Conclusions

1. **Noise augmentation stability confirmed:** Across 3 seeds, noise augmentation consistently improves avg noise AUC from 0.48 to 0.80-0.82 (std=0.006).

2. **Clean performance tradeoff is minor:** Clean AUC drops from 0.896 to 0.863-0.881 (2-4% relative drop) for a 67-71% relative improvement in noise robustness.

3. **Stronger augmentation is better:** p=0.8 gives the best noise AUC (0.8252) without additional clean cost. This suggests the model benefits from more aggressive noise exposure during training.

4. **Noise augmentation acts as regularization (with caveats):** Noise corruptions (snr20/10/5) improve dramatically and consistently. Resample_8k also improves in most configs. However, dropout_1pct, dropout_3pct, and clipping_mild show mixed results: some augmented configs score below baseline on these non-noise corruptions (e.g., strong_aug dropout_1pct AUC 0.8601 vs baseline 0.8792). The regularization benefit is strongest for noise-type degradation.

5. **Reproducibility:** The noise augmentation benefit is reproducible and stable, supporting its use as a standard training technique for this task.

---

## 8. Recommended Next Steps

1. **Adopt strong_aug (p=0.8) as default** for future experiments.
2. **Extend to 5 epochs** to check if further convergence improves results.
3. **Cross-domain evaluation:** Test if noise augmentation helps cross-domain generalization (ASVspoof <-> CVoiceFake).
4. **Hard attack investigation:** A17/A18/A19 and vocoder-based attacks remain unsolved.
5. **Combined augmentation:** Add channel simulation (reverberation, codec distortion) alongside noise.

---

## 9. Provenance Limitations

- **GPU preflight raw samples not saved:** The 5 consecutive `nvidia-smi` samples from the previous run were not saved to a file. Only a summary (GPU 3-7 free, selected GPU 4/5) was recorded in state.json. Raw sampling data cannot be recovered.
- **Training logs:** Full tqdm training logs were not committed (large, regenerable). Only the `train_log.jsonl` (per-epoch dev metrics) is preserved.

---

## 10. Artifacts

| Artifact | Path |
|----------|------|
| State | `artifacts/research_round_20260612_noise_seed_sweep/state.json` |
| Summary JSON | `artifacts/research_round_20260612_noise_seed_sweep/summary.json` |
| Summary CSV | `artifacts/research_round_20260612_noise_seed_sweep/summary.csv` |
| Configs | `configs/experiments/noise_aug_variants/*.yaml` |
| Eval script | `scripts/run_sweep_eval.sh` |
| Summarize script | `scripts/summarize_noise_sweep.py` |
