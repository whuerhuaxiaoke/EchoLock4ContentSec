# EchoLock Generalization & Ablation Report

**Date**: 2026-06-10  
**Run ID**: generalization_20260610_0100  
**Status**: COMPLETE  
**Git commit start**: b9fa49b

---

## 1. Goal & Summary

This round tests whether EchoLock models generalize across datasets and validates the Mamba backend choice.

**Key findings:**
- **Cross-domain generalization is near-random**: models trained on one dataset fail on the other (AUC ~0.40-0.50)
- **BiGRU ≈ Mamba**: BiGRU performs comparably or slightly better than Mamba on both datasets
- **Longer input helps**: 2s input (AUC=0.963) outperforms 1s (AUC=0.940) significantly
- **Per-dataset models are strong**: in-domain accuracy 82-90%

---

## 2. GPU Selection

GPU 4 (NVIDIA A100-SXM4-80GB) selected via 5 consecutive samples:

| Sample | GPU 0 | GPU 1 | GPU 2 | GPU 3 | GPU 4 | GPU 5 | GPU 6 | GPU 7 |
|--------|-------|-------|-------|-------|-------|-------|-------|-------|
| 1 | 78441/94% | 78441/96% | 19175/0% | 3519/0% | **4/0%** | 4/0% | 4/0% | 4/0% |
| 2 | 78441/67% | 78441/65% | 19175/0% | 3519/0% | **4/0%** | 4/0% | 4/0% | 4/0% |
| 3 | 78441/94% | 78441/97% | 19175/0% | 3519/0% | **4/0%** | 4/0% | 4/0% | 4/0% |
| 4 | 78441/93% | 78441/96% | 19175/0% | 3519/0% | **4/0%** | 4/0% | 4/0% | 4/0% |
| 5 | 78441/93% | 78441/97% | 19175/0% | 3519/0% | **4/0%** | 4/0% | 4/0% | 4/0% |

GPU 4-7 all idle. GPU 4 selected.

---

## 3. Environment

- PyTorch: 2.7.1+cu126
- CUDA: 12.6
- mamba_ssm: 2.3.2.post1
- SpeechTokenizer weights: verified present
- Default backend: mamba_ssm

---

## 4. Baseline In-Domain Metrics

| Dataset | Backend | Accuracy | F1 | EER | AUC | N |
|---------|---------|----------|-----|-----|-----|---|
| CVoiceFake | Mamba | 0.8875 | 0.8852 | 0.1188 | 0.9464 | 1600 |
| ASVspoof | Mamba | 0.8200 | 0.7823 | 0.1433 | 0.9200 | 600 |

---

## 5. Cross-Domain Generalization

| Source → Target | Accuracy | F1 | EER | AUC | ΔAUC | ΔEER |
|-----------------|----------|-----|-----|-----|------|------|
| CVoiceFake → ASVspoof | 0.4950 | 0.0257 | 0.5733 | 0.4048 | -0.5416 | +0.4545 |
| ASVspoof → CVoiceFake | 0.4825 | 0.2404 | 0.4975 | 0.4961 | -0.4503 | +0.3788 |

**Conclusion**: Models do not generalize across datasets. Performance drops to near-random (AUC 0.40-0.50). This indicates severe domain-specific overfitting.

---

## 6. Mamba vs BiGRU Ablation

| Dataset | Backend | Accuracy | F1 | EER | AUC |
|---------|---------|----------|-----|-----|-----|
| CVoiceFake | Mamba | 0.8875 | 0.8852 | 0.1188 | 0.9464 |
| CVoiceFake | BiGRU | 0.8981 | 0.8934 | 0.1169 | 0.9464 |
| ASVspoof | Mamba | 0.8200 | 0.7823 | 0.1433 | 0.9200 |
| ASVspoof | BiGRU | 0.8583 | 0.8369 | 0.1433 | 0.9226 |

**Conclusion**: BiGRU performs comparably or slightly better than Mamba. The Mamba advantage is not clear on these subsets. This could change with larger datasets or longer sequences.

---

## 7. Input Length Ablation (CVoiceFake, Mamba)

| max_seconds | max_frames | Accuracy | F1 | EER | AUC |
|-------------|-----------|----------|-----|-----|-----|
| 1.0s | 104 | 0.8706 | 0.8720 | 0.1256 | 0.9401 |
| 2.0s | 204 | 0.9050 | 0.9000 | 0.0925 | 0.9634 |

**Conclusion**: Doubling input length from 1s to 2s improves AUC by +0.023 and reduces EER by -0.033. 4s was not run due to time constraints.

---

## 8. Group Performance Analysis

### CVoiceFake by Attack (Mamba in-domain)

| Attack | N | Accuracy | Notes |
|--------|---|----------|-------|
| none (bonafide) | 800 | 0.9075 | |
| multiband_melgan | 156 | 1.0000 | |
| parallel_wavegan | 168 | 1.0000 | |
| style_melgan | 172 | 1.0000 | |
| world | 172 | 0.9012 | |
| griffin_lim | 132 | 0.3258 | **Worst attack** |

Griffin-Lim is consistently the hardest attack to detect across all experiments.

### ASVspoof by Attack (Mamba in-domain)

| Attack | N | Accuracy | Notes |
|--------|---|----------|-------|
| none (bonafide) | 300 | 0.9933 | |
| A07-A13 | varies | 0.84-1.00 | Generally good |
| A14-A16 | varies | 0.59-0.65 | Moderate |
| A17 | 23 | 0.0435 | **Very poor** |
| A18 | 22 | 0.0000 | **Complete failure** |
| A19 | 19 | 0.0000 | **Complete failure** |

A17-A19 attacks are not detected at all. These are likely neural codec-based or vocoder attacks that are fundamentally different from the training distribution.

---

## 9. Training/Eval Time

| Experiment | Epochs | Training Time | Eval Time |
|------------|--------|---------------|-----------|
| CVoiceFake Mamba | 2 | ~65 min | ~10 min |
| ASVspoof Mamba | 2 | ~12 min | ~5 min |
| CVoiceFake BiGRU | 2 | ~65 min | ~10 min |
| ASVspoof BiGRU | 2 | ~30 min | ~5 min |
| CVoiceFake 1s | 2 | ~65 min | ~5 min |
| CVoiceFake 2s | 2 | ~65 min | ~10 min |

---

## 10. Risk & Interpretation Caveats

1. **Subset scale**: All experiments used balanced subsets (8k CVoiceFake, 2k ASVspoof). Full-dataset results may differ.
2. **Distribution mismatch**: CVoiceFake (5 languages, mp3, TTS attacks) vs ASVspoof (English only, flac, logical access). Different codec/source/attack distributions explain cross-domain failure.
3. **Dev metrics are optimistic**: In-domain eval uses same-distribution data. Cross-domain is the stronger generalization test.
4. **BiGRU comparison caveat**: Only 2 epochs on subsets. Longer training might reveal Mamba advantages on larger datasets.
5. **Griffin-Lim weakness**: Consistently poor detection suggests model relies on artifacts absent in simple vocoders.

---

## 11. Recommendations

1. **Do NOT deploy per-dataset models**: Cross-domain failure means each deployment domain needs its own model.
2. **Domain-mixed training**: Train on combined multi-domain data to learn domain-invariant features.
3. **Threshold calibration**: Current threshold=0.5 is suboptimal. Use EER-derived or per-domain thresholds.
4. **Score normalization**: Apply z-norm or t-norm to normalize scores across domains.
5. **Full-scale training**: Run on complete CVoiceFake (138k) to validate subset findings.
6. **4s input test**: Longer inputs likely help further; worth running when time permits.
7. **Backend choice**: BiGRU is a safe default; Mamba advantage not yet demonstrated on these tasks.

---

## 12. Compliance

- No processes were killed
- Only GPU 4 (confirmed idle via 5 samples) was used
- .secrets/ was not committed (verified in .gitignore)
- No token was printed or stored in committed files
- Existing artifacts were not overwritten
- All new artifacts in artifacts/generalization_20260610_0100/

---

## 13. Artifact Paths

- Cross-dataset eval: artifacts/generalization_20260610_0100/cross_dataset/
- BiGRU ablation: artifacts/generalization_20260610_0100/ablations/cvoice_bigru_eval/, asvspoof_bigru_eval/
- Max seconds ablation: artifacts/generalization_20260610_0100/ablations/max_seconds_{1,2}s_eval/
- Analysis: artifacts/generalization_20260610_0100/analysis/experiment_summary.csv
- Batch infer: artifacts/generalization_20260610_0100/batch_infer/
- Logs: artifacts/generalization_20260610_0100/logs/
- Configs: configs/ablation_cvoicefake_bigru.yaml, configs/ablation_asvspoof_bigru.yaml, configs/ablation_cvoicefake_{1,2,4}s.yaml
