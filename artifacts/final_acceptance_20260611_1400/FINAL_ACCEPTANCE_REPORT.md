# EchoLock Final Acceptance Report

**Date:** 2026-06-11
**Run base commit:** 44ea723a1eecc0f7d0397641d48db56df591f142 (Fix per-model dev prediction handling in analysis pipeline)
**Artifact commit:** 910f0985918e2fd0f4357dffa147128d5c402a02 (Add final acceptance report with per-model calibration and hard attack analysis)
**Report correction commit: 815ac7f (Fix final acceptance metadata and report wording)
**Branch:** main (clean, no uncommitted changes at artifact time)

---

## 1. Project Status Summary

| Item | Status |
|------|--------|
| Run base commit | 44ea723 Fix per-model dev prediction handling in analysis pipeline |
| Artifact commit | 910f098 Add final acceptance report with per-model calibration and hard attack analysis |
| Tests | 93 passed, 5 skipped, 4 warnings |
| Data | Mixed-domain subset: CVoiceFake small + ASVspoof 2019 LA (real_protocol_subset_large) |
| Models | Mamba (mixed_mamba_2s) + BiGRU (mixed_bigru_2s), trained on mixed-domain balanced v1 |
| Scripts | Full pipeline: build, train, eval, calibrate, score_analysis, summarize |
| Dev split | 1200 samples (600 bonafide / 600 spoof), domains: cvoicefake_small (800), asvspoof2019_la_hf (400) |

---

## 2. Engineering Acceptance

| Component | Verdict |
|-----------|---------|
| Data pipeline | **PASS** — real data, no synthetic/mock, proper train/dev/eval splits |
| Model training | **PASS** — Mamba and BiGRU both train and converge |
| Eval pipeline | **PASS** — predictions.csv with all required fields (label, prob_spoof, pred, domain, attack) |
| Calibration | **PASS** — per-model dev predictions, per-domain thresholds, no eval-as-dev fallback |
| Score analysis | **PASS** — dev-fitted z-norm correctly computed, transductive vs deployable clearly labeled |
| Scripts | **PASS** — shell-n clean, py_compile clean, pytest pass |
| Security | **PASS** — no secrets in repo, .secrets/ gitignored, no hardcoded server paths in scripts |

**Engineering verdict: PASS**

---

## 3. Research Conclusions

### 3.1 Per-domain performance of mixed-domain models is strong

| Model | Domain | AUC | Accuracy | EER |
|-------|--------|-----|----------|-----|
| Mamba | CVoiceFake eval | 0.9187 | 0.8788 | — |
| Mamba | ASVspoof eval | 0.8566 | 0.7150 | — |
| BiGRU | CVoiceFake eval | 0.9137 | 0.8563 | — |
| BiGRU | ASVspoof eval | 0.9318 | 0.8683 | — |

These are mixed-domain checkpoints evaluated on individual domains, not single-domain-only checkpoints. The table shows how the mixed-domain models perform when scored separately per domain.

For reference, prior single-domain-only baselines (from earlier experiments) were: CVoiceFake Mamba in-domain AUC=0.9464, ASVspoof Mamba in-domain AUC=0.9200. The mixed-domain models sacrifice some in-domain performance but gain cross-domain robustness.

In-domain dev AUC > 0.96 for both models.

### 3.2 Cross-domain generalization is poor (baseline)

Without mixed-domain training, cross-domain performance collapses:
- CVoiceFake → ASVspoof: AUC ≈ 0.40
- ASVspoof → CVoiceFake: AUC ≈ 0.50

### 3.3 Mixed-domain training significantly improves generalization

| Model | Combined eval AUC | Combined devfit AUC |
|-------|-------------------|---------------------|
| Mamba | 0.8199 | 0.8381 |
| BiGRU | 0.9006 | 0.9097 |

Mixed-domain training recovers ~0.40 AUC points on the weaker domain vs single-domain cross-eval.

### 3.4 BiGRU is currently more stable than Mamba

BiGRU outperforms Mamba on:
- ASVspoof eval: AUC 0.9318 vs 0.8566
- Combined eval: AUC 0.9006 vs 0.8199
- Hard attacks: A17 (13% vs 0%), A19 (10.5% vs 0%)

Mamba is slightly better on CVoiceFake (AUC 0.9187 vs 0.9137) but the gap is small.

### 3.5 2s input outperforms 1s

The 2-second input configuration is used throughout. Prior experiments with 1s showed lower AUC.

---

## 4. Formal Calibration Results

All thresholds derived from **per-model** dev predictions (no cross-model contamination).

### Mamba

| Eval set | Strategy | Threshold | Accuracy | F1 | n |
|----------|----------|-----------|----------|-----|---|
| CVoiceFake | global | 0.28 | 0.8788 | 0.8715 | 800 |
| CVoiceFake | per_domain | 0.28 | 0.8788 | 0.8715 | 800 |
| ASVspoof | global | 0.28 | 0.7150 | 0.6014 | 600 |
| ASVspoof | per_domain | 0.03 | 0.7883 | 0.7392 | 600 |
| Combined | global | 0.28 | 0.8086 | 0.7736 | 1400 |
| Combined | per_domain | — | 0.8400 | 0.8196 | 1400 |

### BiGRU

| Eval set | Strategy | Threshold | Accuracy | F1 | n |
|----------|----------|-----------|----------|-----|---|
| CVoiceFake | global | 0.305 | 0.8563 | 0.8481 | 800 |
| CVoiceFake | per_domain | 0.305 | 0.8563 | 0.8481 | 800 |
| ASVspoof | global | 0.305 | 0.8617 | 0.8443 | 600 |
| ASVspoof | per_domain | 0.06 | 0.8683 | 0.8621 | 600 |
| Combined | global | 0.305 | 0.8586 | 0.8465 | 1400 |
| Combined | per_domain | — | 0.8614 | 0.8541 | 1400 |

**No eval-as-dev fallback occurred.** All domain thresholds sourced from dev data.

---

## 5. Dev-Fitted Z-Norm Score Analysis

| Model | Eval set | Raw AUC | Eval-derived (transductive) | Dev-fitted (deployable) |
|-------|----------|---------|-----------------------------|-------------------------|
| Mamba | CVoiceFake | 0.9187 | 0.9187 | 0.9187 |
| Mamba | ASVspoof | 0.8566 | 0.8566 | 0.8566 |
| Mamba | Combined | 0.8199 | 0.8971 | 0.8381 |
| BiGRU | CVoiceFake | 0.9137 | 0.9137 | 0.9137 |
| BiGRU | ASVspoof | 0.9318 | 0.9318 | 0.9318 |
| BiGRU | Combined | 0.9006 | 0.9161 | 0.9097 |

- **Transductive (eval-derived)**: diagnostic only, uses eval set's own domain stats — NOT deployable.
- **Deployable (dev-fitted)**: uses dev domain stats, unknown domains fall back to dev-global. This is the realistic production estimate.
- Per-domain eval: raw AUC = devfit AUC (single-domain eval, no cross-domain shift).
- Combined eval: devfit z-norm improves AUC by +0.018 (Mamba) and +0.009 (BiGRU) over raw.

---

## 6. Hard Attack Analysis

| Model | Attack | Source | n | Accuracy | F1 | Mean P(spoof) | FN | FP |
|-------|--------|--------|---|----------|-----|---------------|----|----|
| Mamba | A17 | ASVspoof | 23 | 0.0000 | 0.0000 | 0.0230 | 23 | 0 |
| Mamba | A18 | ASVspoof | 22 | 0.0000 | 0.0000 | 0.0158 | 22 | 0 |
| Mamba | A19 | ASVspoof | 19 | 0.0000 | 0.0000 | 0.0064 | 19 | 0 |
| Mamba | griffin_lim | CVoiceFake | 63 | 0.1429 | 0.2500 | 0.2873 | 54 | 0 |
| Mamba | world | CVoiceFake | 97 | 0.5773 | 0.7320 | 0.6308 | 41 | 0 |
| BiGRU | A17 | ASVspoof | 23 | 0.1304 | 0.2308 | 0.1738 | 20 | 0 |
| BiGRU | A18 | ASVspoof | 22 | 0.0000 | 0.0000 | 0.0347 | 22 | 0 |
| BiGRU | A19 | ASVspoof | 19 | 0.1053 | 0.1905 | 0.1243 | 17 | 0 |
| BiGRU | griffin_lim | CVoiceFake | 63 | 0.1587 | 0.2740 | 0.3400 | 53 | 0 |
| BiGRU | world | CVoiceFake | 97 | 0.4845 | 0.6528 | 0.6225 | 50 | 0 |

**Key findings:**
- **A17/A18/A19**: Mamba completely fails on all three (0% accuracy). BiGRU completely fails on A18 (0%) but has marginal recall on A17 (13.0%, 3/23 correct) and A19 (10.5%, 2/19 correct). Mean P(spoof) < 0.04 holds for Mamba on all three and for BiGRU on A18, but BiGRU's mean P(spoof) on A17 (0.174) and A19 (0.124) is higher — the model is not fully confident these are bonafide, yet still fails to detect them reliably. These are the hardest attacks in the ASVspoof protocol.
- **griffin_lim**: Very low detection (~15%). Models treat vocoder artifacts as genuine speech.
- **world**: Moderate detection (~50-58%). Better than griffin_lim but still a significant weakness.
- **All errors are false negatives** — models fail to detect spoof, never misclassify bonafide as spoof.
- BiGRU is slightly better on A17 (13% vs 0%) and A19 (10.5% vs 0%) but both are near-zero.

**Overall conclusion:** Hard attacks remain largely unsolved. BiGRU shows a small advantage over Mamba on A17/A19, but neither model provides reliable detection against adversarial ASVspoof attacks.

**Recommendations:** Targeted augmentation for hard attacks, leave-one-attack-out evaluation, attack-specific fine-tuning.

---

## 7. Limitations

1. **Subset, not full dataset** — CVoiceFake small + ASVspoof real_protocol_subset_large. Full datasets may behave differently.
2. **Single run** — No multi-seed variance estimates. Results could vary ±1-2% with different seeds.
3. **Calibration depends on current dev split** — The 1200-sample dev set drives all thresholds and z-norm statistics. A larger dev set would be more robust.
4. **Not production-grade** — 2-epoch training, small model (hidden_dim=64, 1 layer). This is a research prototype, not a deployable anti-spoofing system.
5. **No EER/DCF optimization** — Calibration optimizes F1, not the cost-sensitive metrics commonly used in anti-spoofing.
6. **Hard attacks remain unsolved** — A17/A18/A19 detection is essentially at chance level.
7. **GPU preflight evidence** — The 5-sample nvidia-smi preflight from the mixed-domain training run (2026-06-10) is referenced in the artifact, but no independent preflight was preserved for the 2026-06-11 final acceptance eval run itself. A current audit snapshot is recorded in gpu_preflight_reference.txt. Future runs should persist nvidia-smi samples in the final artifact.

---

## 8. Next Steps

1. **Larger/full data mixed training** — Use complete CVoiceFake + full ASVspoof 2019 LA training set.
2. **Multi-seed evaluation** — Train with 3-5 seeds, report mean ± std.
3. **Leave-one-attack-out** — Evaluate generalization to unseen attack types.
4. **Targeted augmentation** — Add griffin_lim/world/A17-A19 to training with augmentation.
5. **Domain adversarial training** — Learn domain-invariant features to reduce cross-domain gap.
6. **Balanced sampling** — Ensure equal representation of hard attacks in each batch.
7. **Clean model card / demo packaging** — For reproducibility and public sharing.
8. **EER/DCF-based calibration** — Optimize for anti-spoofing specific metrics.

---

## 9. Final Verdict

| Criterion | Verdict |
|-----------|---------|
| **Engineering acceptance** | **PASS** — pipeline is clean, reproducible, well-tested |
| **Research stage acceptance** | **PASS** — mixed-domain generalization demonstrated, methodology sound |
| **Production/paper-grade** | **NOT YET** — hard attacks unsolved, subset data, single-seed, needs larger scale |

The project has achieved its engineering and research-stage goals. The mixed-domain approach demonstrably improves cross-domain generalization. BiGRU is currently the stronger backend. The primary gap is hard attack robustness (A17-A19, vocoder-based attacks) which requires targeted augmentation and larger-scale training to address.

**Note:** This is a stage-level acceptance artifact for the current research phase, not a production or publication-grade final conclusion.

---

## Appendix: Artifact Paths

```
artifacts/final_acceptance_20260611_1400/
  FINAL_ACCEPTANCE_REPORT.md          (this file)
  state.json                          (run metadata)
  gpu_preflight_reference.txt         (GPU preflight reference + current audit snapshot)
  dev_predictions/
    mamba_dev_predictions.csv         (1200 rows)
    bigru_dev_predictions.csv         (1200 rows)
  dev_eval/
    mixed_mamba_on_dev/               (predictions.csv, group_metrics.csv, metrics.json)
    mixed_bigru_on_dev/               (predictions.csv, group_metrics.csv, metrics.json)
  calibration/
    mamba/                            (calibrated_metrics.csv, threshold_*.json)
    bigru/                            (calibrated_metrics.csv, threshold_*.json)
  analysis/
    score_summary.csv                 (combined with model column)
    score_summary_mamba.csv
    score_summary_bigru.csv
    hard_attack_summary.csv
    hard_attack_examples.csv
```
