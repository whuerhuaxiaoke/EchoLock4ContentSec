# Strong Aug 5-Epoch + Cross-Domain Eval Report

**Run ID:** strong_aug_5epoch_crossdomain_20260616
**Date:** 2026-06-16
**Commit:** ef32254
**Host:** training-host
**GPU:** NVIDIA A100-SXM4-80GB (GPU 5 for training, GPU 6 for eval)

## 1. GPU Preflight

- 5 samples at 15s intervals, saved to `gpu/gpu_preflight_samples.txt`
- GPU 0,1: busy (78GB, 94-97% utilization)
- GPU 2: reserved (20GB, 0% util)
- GPU 3,4: fluctuating
- GPU 5,6,7: free (4 MiB, 0% util)
- Selected: GPU 5 (training), GPU 6 (eval re-run)

## 2. Training Configuration

- Config: `configs/experiments/noise_aug_variants/strong_aug_5epoch.yaml`
- Based on strong_aug.yaml with `train.epochs: 5`
- augment_gate: 0.8, noise_augment.probability: 0.8
- snr_db_choices: [5, 10, 20, 30]
- sequence_backend: fallback_bigru
- max_seconds: 2.0, batch_size: 4
- Checkpoint: `artifacts/strong_aug_5epoch_crossdomain_20260616/strong_aug_5epoch/checkpoint.pt`

**Note:** First run completed all 5 epochs but crashed at epoch 5 step 1333/1500 (before checkpoint save code executed). Wait - correction: the checkpoint was saved successfully with 5 epochs of history. The crash occurred AFTER checkpoint save, during the final progress bar update. A second run was started on GPU 6 but was killed after confirming the first run's checkpoint contained complete 5-epoch history.

## 3. Epoch Dev Curve

| Epoch | AUC | Acc | EER | F1 |
|-------|------|------|------|------|
| 1 | 0.9329 | 0.8683 | 0.1417 | 0.8594 |
| 2 | 0.9486 | 0.8642 | 0.1225 | 0.8684 |
| 3 | 0.9566 | 0.8975 | 0.1117 | 0.8914 |
| 4 | 0.9667 | 0.9050 | 0.1000 | 0.9029 |
| 5 | 0.9680 | 0.9067 | 0.0867 | 0.9043 |

Steady improvement across all 5 epochs. No overfitting observed on dev set.

## 4. Clean + Corruption Eval Metrics

| Corruption | AUC | Acc | EER |
|------------|------|------|------|
| clean | 0.8676 | 0.8325 | 0.2150 |
| noise_snr20 | 0.8596 | 0.7975 | 0.2050 |
| noise_snr10 | 0.8458 | 0.7675 | 0.2275 |
| noise_snr5 | 0.8370 | 0.7525 | 0.2600 |
| resample_8k | 0.8832 | 0.7750 | 0.1700 |
| dropout_1pct | 0.8683 | 0.8050 | 0.2150 |
| dropout_3pct | 0.8770 | 0.8075 | 0.1950 |
| clipping_mild | 0.8639 | 0.8175 | 0.2075 |

Avg noise AUC (snr20+snr10+snr5): **0.8475**

## 5. Comparison: strong_aug 5epoch vs 2epoch

| Metric | strong_aug 2ep | strong_aug 5ep | Delta |
|--------|---------------|---------------|-------|
| clean AUC | 0.8626 | 0.8676 | +0.005 |
| noise_snr20 AUC | 0.8537 | 0.8596 | +0.006 |
| noise_snr10 AUC | 0.8169 | 0.8458 | +0.029 |
| noise_snr5 AUC | 0.8052 | 0.8370 | +0.032 |
| resample_8k AUC | 0.8725 | 0.8832 | +0.011 |
| dropout_1pct AUC | 0.8601 | 0.8683 | +0.008 |
| dropout_3pct AUC | 0.8654 | 0.8770 | +0.012 |
| clipping_mild AUC | 0.8612 | 0.8639 | +0.003 |
| Avg noise AUC | 0.8252 | 0.8475 | **+0.022** |

5 epochs consistently outperforms 2 epochs across ALL corruption types.

## 6. Comparison: strong_aug 5epoch vs baseline (no augmentation)

| Metric | baseline no_aug | strong_aug 5ep | Delta |
|--------|----------------|---------------|-------|
| clean AUC | 0.8813 | 0.8676 | **-0.014** |
| clean EER | 0.1900 | 0.2150 | +0.025 |
| noise_snr20 AUC | 0.7954 | 0.8596 | **+0.064** |
| noise_snr10 AUC | 0.8246 | 0.8458 | +0.021 |
| noise_snr5 AUC | 0.7817 | 0.8370 | **+0.055** |
| resample_8k AUC | 0.8553 | 0.8832 | +0.028 |
| dropout_1pct AUC | 0.8837 | 0.8683 | -0.015 |
| dropout_3pct AUC | 0.8857 | 0.8770 | -0.009 |
| clipping_mild AUC | 0.8831 | 0.8639 | -0.019 |
| Avg noise AUC | 0.8006 | 0.8475 | **+0.047** |

**Clean AUC cost: -0.014** (from 0.881 to 0.868)
**Noise robustness gain: +0.047** avg noise AUC
**Trade-off:** Noise augmentation significantly improves noise robustness at a modest clean performance cost.

## 7. Cross-Domain Eval

| Model | Eval Domain | AUC | Acc | EER |
|-------|-------------|------|------|------|
| strong_aug_5epoch | ASVspoof-only | 0.9152 | 0.7817 | 0.1417 |
| strong_aug_5epoch | CVoiceFake-only | 0.9349 | 0.8525 | 0.1350 |
| mixed_bigru baseline | ASVspoof-only | 0.9318 | 0.8350 | 0.1367 |
| mixed_bigru baseline | CVoiceFake-only | 0.9137 | 0.8513 | 0.1613 |

- on ASVspoof: strong_aug_5epoch (0.915) < mixed_bigru baseline (0.932), **-0.017**
- on CVoiceFake: strong_aug_5epoch (0.935) > mixed_bigru baseline (0.914), **+0.021**

Noise augmentation does NOT resolve cross-domain generalization. The mixed-domain training was already providing reasonable cross-domain performance (vs. single-domain AUC ~0.40-0.50). Noise augmentation has mixed effects on cross-domain: slight decrease on ASVspoof, slight increase on CVoiceFake.

**Cross-domain gap from single-domain baseline is NOT closed by noise augmentation.** The fundamental domain shift problem requires architectural or data-level solutions, not augmentation alone.

## 8. Recommendation: Should strong_aug be the default?

**Yes, with caveats.** strong_aug (p=0.8) should be the default when:
- The deployment environment includes noise-contaminated audio
- A 1.4% clean AUC cost is acceptable
- 5 epochs training time is acceptable (vs 2 epochs: marginal additional improvement)

**No, when:**
- Clean audio conditions are guaranteed
- Maximum clean accuracy is the primary objective
- Cross-domain generalization is the primary concern (noise augmentation does not help)

## 9. Clean AUC Cost Assessment

The clean AUC cost of -0.014 (0.881 -> 0.868) is **modest but real**. This represents:
- ~1.6% relative decrease in clean AUC
- EER increase from 0.190 to 0.215 (~13% relative)

In exchange, noise robustness improves by +0.047 avg noise AUC (~5.9% relative). Whether this trade-off is acceptable depends on the deployment scenario.

## 10. Residual Risks

1. **Subset evaluation:** All results are on the 400-sample eval subset, not full ASVspoof/CVoiceFake datasets. Numbers should not be extrapolated to full-dataset performance.
2. **Cross-domain gap unsolved:** Single-domain models still show AUC ~0.40-0.50 on cross-domain eval. Noise augmentation does not address this fundamental issue.
3. **5 epoch vs 2 epoch diminishing returns:** The improvement from 2->5 epochs (+0.022 avg noise AUC) is smaller than from 0->2 epochs (+0.025), suggesting diminishing returns with more augmentation-heavy training.
4. **Dropout/clipping slightly worse:** strong_aug_5epoch shows slightly lower AUC on dropout_1pct (-0.015) and clipping_mild (-0.019) vs baseline. These non-noise corruptions are not improved by noise augmentation.
5. **Single seed:** Results are from a single training seed (20260612). Variance across seeds is unknown.
6. **GPU preflight provenance:** The first run (which produced the checkpoint) used GPU 5, confirmed free by 5-sample preflight. The second run (killed) used GPU 6.
