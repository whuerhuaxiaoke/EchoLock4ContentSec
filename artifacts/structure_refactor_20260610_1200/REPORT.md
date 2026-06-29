# EchoLock Structure Refactor Report

**Run ID**: structure_refactor_20260610_1200
**Date**: 2026-06-10
**Status**: COMPLETE

---

## 1. Summary

This round restructures the EchoLock project from ad-hoc scripts into a clean research/engineering framework. No training was run; all changes are code, config, documentation, and tests.

## 2. New/Modified Files

### New modules
- echolock/experiments/__init__.py
- echolock/experiments/registry.py - ExperimentSpec, RunState dataclasses
- echolock/experiments/runner.py - unified train/eval/batch_infer runners
- echolock/experiments/reporting.py - metrics aggregation, Markdown/JSON reports
- echolock/experiments/analysis.py - group metrics, error analysis, score distribution
- echolock/data/sampling.py - balanced subset generation with stratified sampling

### New scripts
- scripts/run_eval_suite.py - run cross-domain/in-domain eval from YAML config
- scripts/summarize_experiments.py - summarize experiments into Markdown table

### New configs
- configs/base/ - reference base configs (speechtokenizer, model_mamba, model_bigru)
- configs/experiments/ - 5 complete experiment configs + cross_domain_eval suite

### New documentation
- docs/generalization_findings.md - cross-domain result analysis
- docs/experiment_workflow.md - how to run experiments
- docs/data_manifests.md - manifest format and datasets

### New tests
- tests/test_sampling.py - 6 tests for balanced subset generation
- tests/test_reporting.py - 10 tests for reporting utilities
- tests/test_sequence_backend.py - updated with 7 tests (2 skipped on GPU)

### Modified
- echolock/models/bimamba.py - added fail-fast mode for sequence_backend=mamba_ssm

### Generated
- artifacts/generalization_20260610_0100/STRUCTURED_SUMMARY.md

## 3. Recommended Workflow

### Train
python -m echolock.train --config configs/experiments/cvoicefake_mamba_2s.yaml

### Evaluate
python -m echolock.eval --config ... --checkpoint ... --manifest ... --out ...

### Cross-domain eval suite
python scripts/run_eval_suite.py --suite configs/experiments/cross_domain_eval.yaml

### Generate balanced subset
python scripts/make_cvoicefake_balanced_subset.py
# or: from echolock.data.sampling import generate_split_subsets

### Summarize results
python scripts/summarize_experiments.py --dir artifacts/... --out summary.md

## 4. Backend Configuration

| Config value | Behavior |
|---|---|
| auto (default) | mamba_ssm if available, else BiGRU |
| fallback_bigru | Always BiGRU, even if mamba_ssm available |
| mamba_ssm | Require mamba_ssm, fail fast if unavailable |

## 5. Key Findings (Previous Round)

1. Cross-domain generalization is near-random (AUC 0.40-0.50)
2. BiGRU approximately equals Mamba on current subsets
3. 2s input outperforms 1s (AUC 0.963 vs 0.940)
4. AUC < 0.5 on cross-domain indicates severe domain shift

## 6. Test Results

33 passed, 2 skipped, 0 failed.

## 7. Next Steps

- Mixed-domain training
- Domain-adversarial or domain-balanced sampling
- Score calibration / per-domain threshold
- Full training after generalization strategy validated

## 8. Compliance

- No processes killed
- No GPU used (code-only changes)
- No secrets committed
- No existing artifacts overwritten
- All tests pass
