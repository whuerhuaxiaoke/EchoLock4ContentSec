# EchoLock Final Acceptance Report

**Date:** 2026-06-12
**Validated Commit:** `542b22506a8941e0b832ad0adf8ca68cc4f0b0a1` (short: `542b225`)
**Host:** training-host
**Python:** 3.10.12
**Environment:** `.uv-venv` (uv-managed virtualenv)

> **Provenance note (2026-06-12 metadata correction):**
> The validated commit above (`542b225`) is the engineering state that was
> acceptance-tested and pushed to `origin/main`. An earlier version of this
> report incorrectly listed commit `a41a3f1` as the validated commit.
> This correction only changes acceptance metadata fields; no code, model
> weights, or experiment results were modified.

---

## 1. Test Matrix

| Metric | Value |
|--------|-------|
| Total collected | 129 |
| Passed | 125 |
| Skipped | 4 |
| Failed | 0 |
| Warnings | 5 |
| Duration | ~27s |

### 1.1 Skipped Tests

| Test | Reason |
|------|--------|
| `test_sequence_backend.py::test_default_backend_is_mamba_on_gpu` | Requires CUDA GPU; current host runs CPU-only test suite |
| `test_shell_wrappers.py::test_uses_portable_project_root[run_smoke.sh]` | Shell script not found or not executable in test sandbox |
| `test_shell_wrappers.py::test_uses_portable_project_root[run_demo.sh]` | Shell script not found or not executable in test sandbox |
| `test_shell_wrappers.py::test_uses_portable_project_root[download_optional_resources.sh]` | Shell script not found or not executable in test sandbox |

### 1.2 SpeechTokenizer Real Frontend Status

**Status: PASSED (real integration, not skip)**

The test `test_real_speechtokenizer_frontend_discards_semantic_layer` runs with the real `speechtokenizer` package and real weights. In the current `.uv-venv` environment:
- `speechtokenizer` package is importable
- Weights exist at `weights/speechtokenizer_hubert_avg/{config.json, SpeechTokenizer.pt}`
- The test validates: encode → normalise → discard semantic layer → verify acoustic RVQ shape → verify privacy flags

This is a genuine integration pass, not a smoke/fallback pass. The test exercises:
- `SpeechTokenizerFrontend` with `strict=True`
- Real `SpeechTokenizer.load_from_checkpoint`
- RVQ code normalisation and semantic layer discard
- Privacy flag assertions (`frontend=speechtokenizer`, `semantic_token_discarded=True`, `raw_audio_persisted=False`)

**Important distinction — passed vs skipped:**
- In `.uv-venv` (with `speechtokenizer` installed): this test **PASSED**, confirming real integration works.
- In a plain `.venv` or any environment without the `speechtokenizer` package: this test will **SKIP** with reason "speechtokenizer package is not installed". A skip does NOT confirm the integration works.
- When reporting acceptance results, always distinguish between a genuine pass and a skip. A skipped test means the integration was not verified in that run.

---

## 2. Experiment Conclusions Summary

### 2.1 In-Domain Performance

| Dataset | Backend | Acc | AUC | EER |
|---------|---------|-----|-----|-----|
| CVoiceFake | Mamba | 88.8% | 0.946 | 0.119 |
| ASVspoof | Mamba | 82.0% | 0.920 | 0.143 |
| CVoiceFake | BiGRU | 89.8% | — | — |
| ASVspoof | BiGRU | 85.8% | — | — |

- BiGRU ≈ Mamba on current subsets
- 2s input > 1s input

### 2.2 Cross-Domain Generalization

| Train → Test | AUC |
|--------------|-----|
| CVoiceFake → ASVspoof | ~0.405 |
| ASVspoof → CVoiceFake | ~0.496 |

Cross-domain is near random. This is the primary unsolved challenge.

### 2.3 Noise Robustness (with augmentation)

| Condition | AUC (before) | AUC (after aug) |
|-----------|--------------|-----------------|
| clean | 0.8959 | 0.8813 |
| noise_snr20 | 0.4617 | 0.7954 |
| noise_snr10 | 0.4723 | 0.8246 |
| noise_snr5 | 0.5120 | 0.7817 |

Noise augmentation significantly improves robustness with minor clean-set cost.

---

## 3. Architecture Summary

- **Frontend:** SpeechTokenizer (real) or FallbackAcousticTokenizer (smoke)
- **Sequence backend:** mamba_ssm (GPU) / BiGRU (fallback, auto-selected)
- **Detector:** EchoLockDetector — dual-branch (temporal + spectral), cross-attention, gated fusion
- **Privacy:** Acoustic tokens only; semantic layer discarded; no raw audio in cache

---

## 4. Known Residual Risks

1. **Cross-domain generalization:** Near-random AUC when train/test domains differ. Needs domain adaptation or larger multi-domain training.
2. **Mamba dependency:** `mamba-ssm` is optional and GPU-only. BiGRU fallback is functional but may underperform on larger datasets.
3. **SpeechTokenizer dependency:** `speechtokenizer` is not a standard PyPI package. Installation requires specific build steps. The project gracefully degrades to fallback.
4. **Dataset scale:** Current experiments use subsets. Full-dataset results may differ.
5. **Shell wrapper tests skip:** Three shell wrapper tests skip due to sandbox path issues. These are non-critical but should be investigated for CI.

---

## 5. Recommended Next Steps

1. **Cross-domain:** Domain-adversarial training, multi-domain joint training, or representation alignment
2. **Full-dataset runs:** Scale to complete ASVspoof 2021/2024 + CVoiceFake
3. **SpeechTokenizer ablation:** Compare real vs fallback frontend on same data split
4. **Calibration:** ECE analysis for deployment readiness
5. **CI hardening:** Fix shell wrapper test skips; add GPU CI gate

---

## 6. Reproducibility

To reproduce this acceptance:

```bash
cd <PROJECT_ROOT>
.uv-venv/bin/python -m pytest -q
# Expected: 125 passed, 4 skipped, 0 failed
```

For SpeechTokenizer real frontend:

```bash
.uv-venv/bin/python -m pytest tests/test_speechtokenizer_real_frontend.py -v
# Expected: 1 passed (if speechtokenizer installed and weights present)
```
