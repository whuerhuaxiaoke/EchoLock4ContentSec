# Real SpeechTokenizer Integration Guide

This document explains how the real SpeechTokenizer frontend works, how it differs from the fallback smoke frontend, and how to verify the integration end-to-end.

## Overview

EchoLock supports two frontends:

| Frontend | Package needed | Weights needed | Privacy level | Use case |
|----------|---------------|---------------|---------------|----------|
| `FallbackAcousticTokenizer` | None | None | Low (STFT quantizer) | CI smoke, engineering tests |
| `SpeechTokenizerFrontend` | `speechtokenizer` | `weights/speechtokenizer_hubert_avg/` | High (RVQ acoustic tokens) | Real experiments |

The fallback frontend is a deterministic STFT-based quantizer for engineering smoke tests. It does **not** provide SafeEar-equivalent content privacy. The real SpeechTokenizer frontend encodes audio into RVQ acoustic tokens and discards the semantic token layer, achieving content-privacy-preserving representation.

## Dependencies

### Required Files

```
weights/speechtokenizer_hubert_avg/
  config.json
  SpeechTokenizer.pt
```

Both files must exist. The test checks for both before attempting to load the model.

### Required Package

The `speechtokenizer` package must be importable:

```python
import speechtokenizer  # must succeed
```

This package is **not** on PyPI as a standard install. It typically requires building from source or installing from a specific fork. Check the SpeechTokenizer project repository for current installation instructions.

### Optional: TensorBoard Stub

`SpeechTokenizerFrontend` installs a no-op `torch.utils.tensorboard.SummaryWriter` stub if TensorBoard is not available. This prevents import failures from TensorBoard version conflicts. The stub is injected before loading the SpeechTokenizer model.

## How the Test Works

`tests/test_speechtokenizer_real_frontend.py` has a **dual skip guard**:

```python
try:
    import speechtokenizer
    _HAS_SPEECH_TOKENIZER_PKG = True
except ImportError:
    _HAS_SPEECH_TOKENIZER_PKG = False

_WEIGHTS_PRESENT = CONFIG.exists() and CHECKPOINT.exists()

@pytest.mark.skipif(not _WEIGHTS_PRESENT, reason="SpeechTokenizer weights are not present")
@pytest.mark.skipif(not _HAS_SPEECH_TOKENIZER_PKG, reason="speechtokenizer package is not installed ...")
def test_real_speechtokenizer_frontend_discards_semantic_layer():
    ...
```

This means:
- If weights are missing -> skip with "weights are not present"
- If weights present but package missing -> skip with "package is not installed"
- If both present -> runs the real integration test

The test validates:
1. `SpeechTokenizerFrontend` with `strict=True` loads the real model
2. `model.encode()` returns RVQ codes
3. Codes are normalised to `[B, Q, T]` layout
4. Semantic layer (`codes[:, :1, :]`) is discarded
5. Acoustic layers (`codes[:, 1:, :]`) have the expected shape
6. `AcousticTokenBatch` fields are correct (tokens, mask, frontend_name)
7. Privacy flags are set correctly

## How to Run

### With speechtokenizer installed

```bash
.uv-venv/bin/python -m pytest tests/test_speechtokenizer_real_frontend.py -v
# Expected: 1 passed
```

### Without speechtokenizer installed

```bash
.venv/bin/python -m pytest tests/test_speechtokenizer_real_frontend.py -v
# Expected: 1 skipped (reason: "speechtokenizer package is not installed ...")
```

### Force-fail instead of skip

If you want the test to **fail** rather than skip when dependencies are missing (e.g., in a CI gate that requires the real frontend):

```bash
.uv-venv/bin/python -m pytest tests/test_speechtokenizer_real_frontend.py -v --runxfail
```

Or add a CI check that asserts the package is importable before running the test suite.

## Distinguishing Fallback vs Real

When running the full test suite, look at the test file name:

| Test file | What it tests |
|-----------|--------------|
| `test_speechtokenizer_real_frontend.py` | Real SpeechTokenizer (skip if deps missing) |
| `test_privacy_frontend.py` | FallbackAcousticTokenizer smoke + privacy flags |
| `test_fallback_frontend_encode.py` | Fallback encode shape/dtype |

The fallback tests always pass (no external dependencies). The real test may pass or skip depending on the environment.

In the acceptance report, a skipped real frontend test means:
- The code path is correct (skip guard works)
- But the integration was NOT verified in that run

A passed real frontend test means:
- The full encode -> normalise -> discard -> verify pipeline was exercised
- This is a genuine integration pass

## Acceptance Reporting

When writing acceptance reports:

- **"PASSED"** for the real frontend test -> the integration is verified
- **"SKIPPED"** -> the integration is NOT verified; report the skip reason
- Never report a skipped test as "passed" or imply the integration works

## Architecture Notes

The `SpeechTokenizerFrontend` class:
- Lazily loads the model on first `encode()` call
- Falls back to `FallbackAcousticTokenizer` if `strict=False` and loading fails
- With `strict=True`, any load failure raises immediately (no fallback)
- `_install_tensorboard_stub()` handles TensorBoard compatibility
- `_normalise_codes()` handles both `[Q,B,T]` and `[B,Q,T]` layouts from SpeechTokenizer
