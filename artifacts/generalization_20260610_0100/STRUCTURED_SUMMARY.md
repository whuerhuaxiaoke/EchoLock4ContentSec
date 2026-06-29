# EchoLock Generalization & Ablation — Structured Summary

**Status**: complete
**Run**: generalization_20260610_0100
**Git**: b9fa49b

## In-Domain Baselines

| Dataset | Backend | Accuracy | F1 | EER | AUC | N |
| --- | --- | --- | --- | --- | --- | --- |
| ablation_cvoice_bigru | fallback_bigru | 0.8981 | 0.8934 | 0.1169 | 0.9464 | N/A |
| ablation_asvspoof_bigru | fallback_bigru | 0.8583 | 0.8369 | 0.1433 | 0.9226 | N/A |
| ablation_max_seconds_1s | mamba_ssm | 0.8706 | 0.8720 | 0.1256 | 0.9401 | N/A |
| ablation_max_seconds_2s | mamba_ssm | 0.9050 | 0.9000 | 0.0925 | 0.9634 | N/A |

## Cross-Domain Results

| Direction | Accuracy | EER | AUC | ΔAUC | Score Polarity Warning |
| --- | --- | --- | --- | --- | --- |
| cross_dataset_cvoice_on_asvspoof | 0.4950 | 0.5733 | 0.4048 | -0.5252 | WARNING: AUC=0.4048 < 0.5, possible score polarity inversion or severe domain shift (effective AUC=0.5952) |
| cross_dataset_asvspoof_on_cvoice | 0.4825 | 0.4975 | 0.4961 | -0.4339 | WARNING: AUC=0.4961 < 0.5, possible score polarity inversion or severe domain shift (effective AUC=0.5039) |

## Key Findings

1. **Cross-domain generalization is near-random** (AUC ~0.40-0.50). Models overfit to training dataset.
2. **BiGRU ≈ Mamba** on current subsets. Mamba advantage not demonstrated.
3. **2s > 1s** input length (AUC 0.963 vs 0.940). Default to 2s for future experiments.
4. **AUC < 0.5** on cross-domain indicates severe domain shift, not just poor calibration.

## Next Steps

- Mixed-domain training to improve generalization
- Domain-adversarial or domain-balanced sampling
- Score calibration / per-domain threshold
- Full training only after generalization strategy is validated
