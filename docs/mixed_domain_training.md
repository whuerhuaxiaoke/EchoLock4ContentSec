# Mixed-Domain Generalization Training

## Motivation

Previous experiments (v0.2) showed that single-domain training fails catastrophically when evaluated cross-domain:

| Direction | AUC |
|---|---|
| CVoiceFake -> ASVspoof | ~0.405 |
| ASVspoof -> CVoiceFake | ~0.496 |

Both are near-random (0.5), indicating severe domain overfitting. This document describes the v0.3 mixed-domain training strategy to address this.

## Strategy

### Mixed-Domain Dataset

Combine CVoiceFake and ASVspoof balanced subsets into a single training set:

| Split | CVoiceFake | ASVspoof | Total |
|---|---|---|---|
| train | 4000 (2000 bonafide + 2000 spoof) | 2000 (1000 bonafide + 1000 spoof) | 6000 |
| dev | 800 | 400 | 1200 |
| eval_combined | 800 | 600 | 1400 |
| eval_cvoicefake | 800 | 0 | 800 |
| eval_asvspoof | 0 | 600 | 600 |

Domain labels (`cvoicefake_small`, `asvspoof2019_la_hf`) are preserved in each manifest row.

### Domain-Balanced Sampling

Implemented `DomainLabelBalancedBatchSampler` in `echolock/data/sampling.py`:

Two modes:

1. **replacement=False** (default, "grouped balanced until exhaustion"):
   - Groups samples by (domain, label) into 4 buckets
   - Each batch draws evenly from each bucket
   - Once the smallest group is exhausted, later batches may become domain-imbalanced
   - NOT per-batch balanced for the entire epoch — best-effort until exhaustion

2. **replacement=True** ("cycling balanced"):
   - Each batch draws from all (domain, label) groups with replacement
   - Continues for `steps_per_epoch` batches
   - Every batch covers all groups
   - Requires `steps_per_epoch` to be set
   - **Requires `batch_size >= n_groups`** (number of domain-label groups).
     With 2 domains x 2 labels = 4 groups, `batch_size` must be >= 4.
     Raises `ValueError` if violated.

### Configuration

```yaml
data:
  sampler: domain_label_balanced
  sampler_replacement: false  # true for cycling balanced mode
  steps_per_epoch: null       # required when replacement=true
```

Enabled in both `mixed_domain_mamba_2s.yaml` and `mixed_domain_bigru_2s.yaml`.

## Models

### Mixed Mamba

- Backend: mamba_ssm
- Input: 2 seconds (96 frames)
- Domain-balanced sampling enabled
- 2 epochs, lr=0.001

### Mixed BiGRU

- Backend: fallback_bigru
- Same config as Mamba except sequence_backend

## Evaluation

Evaluate each model on:
1. CVoiceFake eval only
2. ASVspoof eval only
3. Combined eval

Compare with baselines:
- In-domain single-domain Mamba (CV: acc=0.8875, AUC=0.946; ASV: acc=0.82, AUC=0.920)
- Cross-domain (AUC ~0.40-0.50)

### Threshold Calibration

1. Learn optimal threshold from mixed dev set (global and per-domain)
2. Apply to eval sets
3. Compare calibrated vs threshold=0.5

**Important:** Calibration requires per-model dev predictions. Each model
must use its own dev predictions because:
- Dev predictions are checkpoint-specific outputs
- Different models have different score distributions
- Cross-model dev predictions would produce incorrect calibration

The analysis pipeline (`run_analysis_pipeline.sh`) accepts separate
`--mamba-dev-predictions` and `--bigru-dev-predictions` parameters.
If a model's dev predictions are not provided, that model's calibration
is skipped (only transductive diagnostics available).

### Score Normalization

- Global z-score normalization
- Per-domain z-score normalization
- AUC polarity check (flag if AUC < 0.5)

Dev-fitted per-domain z-norm: fits mean/std on dev predictions, applies to eval.
Unknown domains fall back to dev-global stats (not eval stats).

**Important:** Dev-fitted z-norm is also per-model. The analysis pipeline
runs separate score analysis for each model with its respective dev predictions.
Output files are split:
- `score_summary_mamba.csv`: Mamba model results
- `score_summary_bigru.csv`: BiGRU model results
- `score_summary.csv`: Combined summary

## Expected Outcomes

- Mixed training should produce models with AUC > 0.80 on BOTH domains
- Domain-balanced sampling should reduce domain bias
- Per-domain thresholds may further improve accuracy
- Worst-case group EER should improve vs single-domain cross-eval

## Attack Attribution Note

**Correction** (audit 2026-06-10): The original REPORT.md incorrectly stated that A17/A18/A19 are CVoiceFake attacks. In reality:

- **ASVspoof attacks**: IDs follow the pattern `A` + digits (e.g., A07, A08, ..., A19). These come from the ASVspoof 2019 LA protocol.
- **CVoiceFake attacks**: Named after vocoders (e.g., `griffin_lim`, `world`, `parallel_wavegan`, `style_melgan`, `multiband_melgan`).

Use `classify_attack_source(domain, attack)` from `echolock/experiments.analysis` to classify attacks programmatically.

## Next Steps (post v0.3)

- Leave-one-attack-out evaluation
- Domain adversarial training
- Larger mixed training (full datasets)
- Per-domain calibration in production
- Codec/language balanced sampling
- Cross-lingual generalization tests
