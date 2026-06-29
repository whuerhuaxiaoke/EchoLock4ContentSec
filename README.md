# EchoLock4ContentSec

EchoLock4ContentSec is a research prototype for content-privacy-preserving audio
deepfake detection. It follows the SafeEar direction of detecting spoofed audio
from acoustic tokens rather than storing or training directly on raw waveform
content. The current implementation is a usable experiment scaffold, not a
finished product or a formal SafeEar reproduction.

This README is written for a collaborator who will clone the private repository
onto a separate server and continue training/evaluation there. Paths below are
project-relative on purpose; do not rely on any previous author's server paths.

## What This Project Does

The task is binary audio spoof detection:

- input: an audio file or a manifest row
- output: `bonafide` vs `spoof`, plus a spoof score
- privacy boundary: use acoustic RVQ tokens, discard the semantic token layer,
  and avoid committing raw audio, token caches, checkpoints, or prediction dumps

The real frontend uses SpeechTokenizer acoustic tokens:

```text
audio -> SpeechTokenizer RVQ codes -> discard semantic layer -> acoustic tokens
      -> EchoLockDetector -> spoof score
```

A fallback acoustic tokenizer is kept for CI and engineering smoke tests. It is
not equivalent to the real SpeechTokenizer path and must not be used for privacy
claims.

## Current Status

Engineering status as of the current handoff:

- full test suite has been green in the maintained environment
- real SpeechTokenizer integration test has passed when the package and weights
  are installed
- mixed-domain BiGRU training/evaluation runs end-to-end
- Mamba support exists as an optional backend, but BiGRU is the stable fallback
- transmission-noise robustness is the best-developed research thread

Main empirical findings from committed reports:

| Area | Current Finding |
|---|---|
| In-domain subsets | Mamba/BiGRU reach usable AUC on CVoiceFake and ASVspoof subsets. |
| Single-domain cross-dataset generalization | Poor; CVoiceFake -> ASVspoof and ASVspoof -> CVoiceFake are near-random in early experiments. |
| Mixed-domain training | Much stronger per-domain eval than single-domain transfer, but not a solved generalization story. |
| 2s vs 1s input | 2s input is clearly better in current ablations. |
| Noise augmentation | Stable improvement on synthetic transmission noise, with a clean-set tradeoff. |
| Strong augmentation | `augment_gate=0.8` and `noise_augment.probability=0.8` is best so far for noisy deployment. |

Most recent strong augmentation result:

| Model | Clean AUC | Avg Noise AUC | Notes |
|---|---:|---:|---|
| true no-augmentation reference | 0.8959 | 0.4820 | Strong clean performance, collapses under noise. |
| standard noise augmentation, 2 epochs | 0.8813 | 0.8006 | First stable robustness gain. |
| strong augmentation, 2 epochs | 0.8626 | 0.8252 | Better noise robustness, larger clean cost. |
| strong augmentation, 5 epochs | 0.8676 | 0.8475 | Best current noise robustness; still subset-only and single-seed. |

Important caveat: the "cross-domain" files in the latest strong-augmentation
artifact are domain-sliced evals of a mixed-domain trained model. They are not
the same as training on one dataset and testing on the other.

## Repository Map

```text
echolock/
  data/                 dataset loading, manifests, waveform augmentations
  experiments/          experiment registry/runner/report helpers
  models/               EchoLockDetector and sequence backends
  tokenizers/           SpeechTokenizer frontend and fallback frontend
  robustness/           transmission corruption helpers

configs/
  base/                 reusable frontend/model/data fragments
  experiments/          ASVspoof, CVoiceFake, mixed-domain, noise-aug configs
  experiments/noise_aug_variants/
                        seed sweep and strong-augmentation configs

scripts/
  build_mixed_domain.py
  run_eval_suite.py
  run_noise_seed_sweep.sh
  run_strong_aug_5epoch_eval.sh
  summarize_noise_sweep.py
  download_real_protocol_resources.py

docs/
  real_speechtokenizer_integration.md
  resource_audit.md
  generalization_findings.md
  mixed_domain_training.md
  privacy_boundary.md

artifacts/
  committed reports and lightweight metrics only
```

Large, private, or regenerable outputs should stay out of Git:

- raw audio
- dataset archives
- SpeechTokenizer weights
- checkpoints
- token caches
- `predictions.csv`
- training logs
- local absolute paths
- API tokens and `.secrets/`

## Fresh Server Setup

Use Python 3.10. The original experiments used uv-managed virtual environments,
but a normal virtualenv is also fine.

```bash
git clone <PRIVATE_REPO_URL> EchoLock4ContentSec
cd EchoLock4ContentSec

# Recommended
uv venv .uv-venv --python 3.10
.uv-venv/bin/python -m pip install -U pip
.uv-venv/bin/python -m pip install -e ".[all]"

# Or, if uv is unavailable
python3.10 -m venv .venv
.venv/bin/python -m pip install -U pip
.venv/bin/python -m pip install -e ".[all]"
```

For GPU training, install a PyTorch build compatible with your CUDA driver. If
you want to try the Mamba backend, install `mamba-ssm` separately and use
`sequence_backend: mamba_ssm` or `auto`. If it is unavailable, use
`sequence_backend: fallback_bigru`.

## Required External Resources

Review licenses and access rules before downloading or redistributing any third
party data/model. See `docs/resource_audit.md` for the long-form resource list.

### SpeechTokenizer Weights

The real frontend expects:

```text
weights/speechtokenizer_hubert_avg/config.json
weights/speechtokenizer_hubert_avg/SpeechTokenizer.pt
```

Known sources:

- SpeechTokenizer repo: https://github.com/ZhangXInFD/SpeechTokenizer
- Hugging Face weights: https://huggingface.co/fnlp/SpeechTokenizer
- The Hugging Face page may redirect to OpenMOSS-Team/SpeechTokenizer.

The `speechtokenizer` Python package is not a standard PyPI dependency in this
project. Install it from the upstream SpeechTokenizer instructions, then verify:

```bash
.uv-venv/bin/python - <<'PY'
import speechtokenizer
print("speechtokenizer import OK")
PY

.uv-venv/bin/python -m pytest tests/test_speechtokenizer_real_frontend.py -q
```

If package or weights are missing, this test should skip rather than fail. A
skip means the real frontend was not verified in that run.

### Datasets

Datasets are not committed. Put local copies under `data/` and generate
manifests on your server.

Resources used or referenced:

- ASVspoof family: https://www.asvspoof.org/
- ASVspoof 2019 LA Hugging Face mirror used by helper script:
  `Bisher/ASVspoof_2019_LA`
- CVoiceFake Zenodo records:
  - https://zenodo.org/records/11124319
  - https://zenodo.org/records/14062964
- ReplayDF reference dataset:
  https://huggingface.co/datasets/mueller91/ReplayDF

The helper downloader is guarded by an environment variable:

```bash
ECHOLOCK_ALLOW_BIG_DOWNLOAD=1 \
  .uv-venv/bin/python scripts/download_real_protocol_resources.py --root .
```

After downloading/extracting data, build manifests. Typical examples:

```bash
.uv-venv/bin/python scripts/prepare_cvoicefake_small_manifest.py \
  --root data/cvoicefake_small/extracted/CVoiceFake_small \
  --out data/cvoicefake_small/full_manifest.csv

.uv-venv/bin/python scripts/export_asvspoof_hf_subset.py --help
.uv-venv/bin/python scripts/make_cvoicefake_balanced_subset.py --help
.uv-venv/bin/python scripts/build_mixed_domain.py --help
```

Manifests use:

```text
utt_id,path,label,attack,domain,language,codec,replay,split,transcript
```

Prefer project-relative paths such as `data/.../sample.flac`. Do not commit
server-specific absolute paths.

## Smoke Tests

Fallback smoke path, no real SpeechTokenizer required:

```bash
.uv-venv/bin/python scripts/make_smoke_dataset.py --out data/smoke --n 128
.uv-venv/bin/python -m echolock.train --config configs/smoke.yaml
.uv-venv/bin/python -m echolock.eval \
  --config configs/smoke.yaml \
  --checkpoint artifacts/smoke/checkpoint.pt \
  --manifest data/smoke/eval.csv \
  --out artifacts/smoke
```

Real SpeechTokenizer smoke path:

```bash
.uv-venv/bin/python artifacts/followup/verify_speechtokenizer_encode.py
.uv-venv/bin/python -m echolock.train --config configs/smoke_speechtokenizer.yaml
.uv-venv/bin/python -m echolock.eval \
  --config configs/smoke_speechtokenizer.yaml \
  --checkpoint artifacts/smoke_speechtokenizer/checkpoint.pt \
  --manifest data/smoke/eval.csv \
  --out artifacts/smoke_speechtokenizer
```

## Main Training Recipes

### Mixed-Domain BiGRU Baseline

```bash
.uv-venv-gpu/bin/python -m echolock.train \
  --config configs/experiments/mixed_domain_bigru_2s.yaml
```

### Standard Noise Augmentation

```bash
.uv-venv-gpu/bin/python -m echolock.train \
  --config configs/experiments/mixed_domain_bigru_2s_noise_aug.yaml
```

### Strong Noise Augmentation, 5 Epochs

```bash
.uv-venv-gpu/bin/python -m echolock.train \
  --config configs/experiments/noise_aug_variants/strong_aug_5epoch.yaml

bash scripts/run_strong_aug_5epoch_eval.sh
```

Before any GPU run, sample `nvidia-smi` repeatedly and use only an idle GPU.
Save raw preflight samples in the new artifact directory.

## Evaluation and Reports

Common evaluation commands:

```bash
.uv-venv/bin/python -m echolock.eval \
  --config <config.yaml> \
  --checkpoint <checkpoint.pt> \
  --manifest <eval.csv> \
  --out <artifact/eval_dir>

.uv-venv/bin/python scripts/run_eval_suite.py \
  --suite configs/experiments/cross_domain_eval.yaml

.uv-venv/bin/python scripts/summarize_noise_sweep.py \
  --artifact-dir artifacts/research_round_20260612_noise_seed_sweep
```

For artifact handoff, commit only lightweight summaries:

- `REPORT.md`
- `state.json`
- `summary.csv`
- `summary.json`
- `metrics.json`
- `group_metrics.csv`

Do not commit checkpoints, logs, predictions, token caches, or raw audio.

## Current Best Next Tasks

1. Fix the latest strong-augmentation report wording:
   - label `0.8813 / 0.8006` as standard 2-epoch noise augmentation, not true
     no-augmentation baseline
   - call the latest ASVspoof/CVoiceFake evals "domain-sliced mixed-domain
     evaluation", not true single-source cross-domain transfer
2. Run true cross-domain experiments:
   - train CVoiceFake-only -> evaluate ASVspoof
   - train ASVspoof-only -> evaluate CVoiceFake
   - compare with mixed-domain strong augmentation
3. Multi-seed validation for `strong_aug_5epoch`.
4. Full-dataset scale-up after storage/license review.
5. Investigate domain adaptation:
   - domain-adversarial loss
   - domain-balanced calibration
   - per-domain thresholds
   - representation alignment
6. Investigate non-noise transmission degradations:
   - codec compression
   - reverberation
   - clipping
   - packet/dropout simulation

## Test and Audit Checklist

Before pushing handoff or experiment commits:

```bash
.uv-venv/bin/python -m py_compile echolock/data/dataset.py echolock/train.py scripts/summarize_noise_sweep.py
.uv-venv/bin/python -m pytest tests/test_summarize_noise_sweep.py -q
.uv-venv/bin/python -m pytest tests/test_noise_augment.py tests/test_corruptions.py -q
.uv-venv/bin/python -m pytest tests/test_speechtokenizer_real_frontend.py -q
.uv-venv/bin/python -m pytest -q
bash -n scripts/run_noise_seed_sweep.sh scripts/run_sweep_eval.sh scripts/run_strong_aug_5epoch_eval.sh
git diff --check
git status --short --branch
git grep -I -n -P "github_pat_[A-Za-z0-9_]+|hf_[A-Za-z0-9]{20,}" -- . || true
git ls-files | grep -E "(^|/)(checkpoint|token_cache|wandb|pytest\\.log|predictions\\.csv)$|\\.pt$|\\.pth$|\\.ckpt$" || true
```

Expected policy for a clean handoff:

- no secrets in Git
- no server-specific absolute paths in committed text files
- no committed `predictions.csv`
- no committed checkpoints or token caches
- reports distinguish real passes from skipped tests
- subset results are described as subset results, not full-dataset claims

## Privacy and Security Notes

The repository has been prepared for collaborator handoff by avoiding private
server paths in this README and by treating prediction dumps and local paths as
regenerable artifacts. If you generate new manifests or predictions on your own
server, keep them relative to the project root and do not commit machine-specific
absolute paths.

This project is research code. It is not production security software, not a
formal privacy proof, and not a replacement for dataset/license review.
