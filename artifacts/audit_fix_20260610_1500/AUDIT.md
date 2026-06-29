# EchoLock v0.3 Mixed-Domain Audit Fix Report

**Date**: 2026-06-10
**Scope**: Fix 6 audit issues found in mixed-domain experiment (0868ffd)
**Commit start**: 0868ffd

## 1. Audit Issues Found

### Issue 1: DomainLabelBalancedBatchSampler Overstated Claims
**Problem**: Docstring and docs claimed "each batch draws evenly from each group" for the entire epoch. In reality, with unequal group sizes (CVoiceFake 4000 / ASVspoof 2000), the smaller group exhausts first and later batches become CVoiceFake-only.

**Fix**:
- Updated docstring to clarify "grouped balanced until exhaustion" for default mode
- Added `replacement=True` mode that cycles through groups for `steps_per_epoch` batches, ensuring every batch covers all groups
- Updated `docs/mixed_domain_training.md` with both modes documented
- Config support: `data.sampler_replacement: true/false`, `data.steps_per_epoch: N`

### Issue 2: Per-Domain Calibration Applied Globally
**Problem**: `scripts/calibrate_and_eval.py` applied each domain's threshold to the *entire* eval set, not row-by-row by domain. This made "per-domain threshold" results misleading for combined eval.

**Fix**:
- Per-domain threshold now applied per-row based on each sample's domain
- Unknown domains (not in dev) fallback to global threshold with warning
- Output includes `threshold_application_report.json` with fallback details
- `calibrated_metrics.csv` distinguishes `threshold_source=global` vs `threshold_source=per_domain`
- Removed misleading "asvspoof2019_la_hf threshold applied to whole combined set" rows

### Issue 3: Per-Domain Z-Score Normalization is Transductive
**Problem**: `scripts/score_analysis.py` used eval set's own domain mean/std for z-norm, which is a transductive analysis (not deployable — production can't use future eval statistics).

**Fix**:
- Added clear documentation: eval-derived per-domain z-norm = "transductive diagnostic, not deployable"
- Added dev-fitted normalization mode: fit domain stats on dev, apply to eval
- New `--dev-predictions` CLI arg for score_analysis.py
- Output distinguishes `per_domain_znorm_auc` (transductive) from `devfit_domain_znorm_auc` (deployable)
- Note: dev predictions not available for this run, so dev-fitted metrics are skipped with clear explanation

### Issue 4: GPU Usage Record Inconsistency
**Problem**: REPORT.md claimed "GPU 4 and GPU 5 for training" but preflight.log only confirmed GPU 4 selection. GPU 5 was idle but not confirmed as used.

**Fix** (documentation only — original REPORT.md preserved):
- AUDIT.md clarifies: preflight evidence shows selected GPU 4 only
- Updated `docs/experiment_workflow.md` with GPU reporting guidelines
- Future reports should record `actual_cuda_visible_devices` separately from `gpu_samples`

### Issue 5: Attack Attribution Error
**Problem**: REPORT.md section 8 listed A17/A18/A19 as "CVoiceFake attacks". This is wrong — Axx IDs are ASVspoof attack IDs; CVoiceFake attacks use vocoder names (griffin_lim, world, etc.).

**Fix**:
- Added `classify_attack_source(domain, attack)` helper to `echolock/experiments/analysis.py`
- Rules: domain contains "cvoicefake" → CVoiceFake; domain contains "asvspoof" → ASVspoof; vocoder names → CVoiceFake; A+digits → ASVspoof
- Updated `docs/mixed_domain_training.md` and `docs/generalization_findings.md` with correct attribution
- Added `tests/test_attack_source.py` with 8 test cases

### Issue 6: build_mixed_domain.py Hardcoded Absolute Path
**Problem**: `scripts/build_mixed_domain.py` had `BASE = Path("/absolute/server/path/...")` hardcoded.

**Fix**:
- Refactored to CLI arguments: `--project-root`, `--cv-dir`, `--asv-dir`, `--out-dir`, `--seed`
- Defaults match current directory structure when run from project root
- Added `tests/test_build_mixed_domain.py` including a test that verifies no hardcoded paths remain

## 2. Historical Reports

Original `artifacts/mixed_domain_20260610_1205/REPORT.md` is **NOT modified**. This AUDIT.md serves as the correction document. Future reports should:
- Use `classify_attack_source()` for attack attribution
- Record `actual_cuda_visible_devices` in GPU logs
- Apply per-domain thresholds row-by-row
- Label z-score normalization as "transductive diagnostic" unless using dev-fitted stats

## 3. Corrected Methodology

### Sampling
- Default mode: "grouped balanced until exhaustion" — balanced batches until smallest group runs out
- Optional mode: "cycling balanced" with `replacement=True` — every batch covers all groups

### Calibration
- Global: one threshold from all dev data, applied to all eval rows
- Per-domain: each eval row uses threshold from its own domain; unknown domains fallback to global

### Score Normalization
- Eval-derived z-norm: diagnostic only, uses eval's own domain stats (transductive)
- Dev-fitted z-norm: deployable, uses dev domain stats applied to eval

### Attack Source
- ASVspoof: A + digits (A07–A19)
- CVoiceFake: vocoder names (griffin_lim, world, parallel_wavegan, etc.)

## 4. Calibration Recheck

Dev predictions are not available for this experiment (only eval predictions exist). Therefore:
- Cannot recompute per-domain calibration with corrected logic on dev→eval
- Existing `calibration_recheck/` contains only code smoke test results
- For formal calibration recheck, re-run `calibrate_and_eval.py` with dev predictions

## 5. Files Changed

| File | Change |
|------|--------|
| `echolock/data/sampling.py` | Updated docstring, added replacement mode |
| `echolock/train.py` | Support `sampler_replacement` and `steps_per_epoch` config |
| `echolock/experiments/analysis.py` | Added `classify_attack_source()` |
| `scripts/calibrate_and_eval.py` | Fixed per-domain threshold to be per-row |
| `scripts/score_analysis.py` | Added dev-fitted normalization, clarified transductive label |
| `scripts/build_mixed_domain.py` | CLI args instead of hardcoded paths |
| `docs/mixed_domain_training.md` | Updated sampler docs, attack attribution correction |
| `docs/generalization_findings.md` | Added attack source classification section |
| `docs/experiment_workflow.md` | Added sampler options and GPU reporting guidelines |
| `tests/test_sampling.py` | Added replacement mode tests |
| `tests/test_calibration.py` | New: per-domain calibration tests |
| `tests/test_build_mixed_domain.py` | New: CLI args and output tests |
| `tests/test_attack_source.py` | New: attack classification tests |

## 6. Test Results

- py_compile: 6/6 scripts pass
- pytest: 43 new tests pass, 14 existing tests pass, 2 skipped (GPU-only)

## 7. Next Steps

1. Re-run calibration with dev predictions when available
2. Consider running `replacement=True` sampler in next training round
3. Investigate hard attacks (A17, A18, A19, griffin_lim) with targeted augmentation
4. Full-scale mixed-domain training with larger subsets
