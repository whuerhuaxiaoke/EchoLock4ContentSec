# EchoLock Experiment Workflow

## Quick Start

### 1. Train a model

```bash
python -m echolock.train --config configs/experiments/cvoicefake_mamba_2s.yaml
```

### 2. Evaluate on same dataset

```bash
python -m echolock.eval \
  --config configs/experiments/cvoicefake_mamba_2s.yaml \
  --checkpoint artifacts/experiments/cvoicefake_mamba_2s/checkpoint.pt \
  --manifest data/cvoicefake_small/balanced_subset/eval.csv \
  --out artifacts/experiments/cvoicefake_mamba_2s/eval
```

### 3. Cross-domain evaluation

```bash
# Run full suite:
python scripts/run_eval_suite.py --suite configs/experiments/cross_domain_eval.yaml

# Or manually:
python -m echolock.eval \
  --config configs/experiments/cvoicefake_mamba_2s.yaml \
  --checkpoint artifacts/experiments/cvoicefake_mamba_2s/checkpoint.pt \
  --manifest data/asvspoof_hf/real_protocol_subset_large/eval.csv \
  --out artifacts/experiments/cvoicefake_mamba_2s/cross_on_asvspoof
```

### 4. Generate balanced subset

```bash
python scripts/make_cvoicefake_balanced_subset.py \
  --manifest-dir data/cvoicefake_small/manifests \
  --out-dir data/cvoicefake_small/balanced_subset \
  --train-per-class 4000 --dev-per-class 800 --eval-per-class 800
```

Or programmatically:

```python
from echolock.data.sampling import generate_split_subsets

report = generate_split_subsets(
    manifest_dir="data/cvoicefake_small/manifests",
    out_dir="data/cvoicefake_small/balanced_subset",
    train_per_class=4000,
    seed=20260609,
)
```

### 5. Summarize experiments

```bash
python scripts/summarize_experiments.py --dir artifacts/generalization_20260610_0100 --out summary.md
```

## Backend Configuration

### Auto-detect (default)

```yaml
model:
  sequence_backend: auto  # Uses mamba_ssm if available, else fallback_bigru
```

### Force BiGRU

```yaml
model:
  sequence_backend: fallback_bigru  # Always uses BiGRU, even if mamba_ssm available
```

### Force Mamba (fail if unavailable)

```yaml
model:
  sequence_backend: mamba_ssm  # Fails fast if mamba_ssm not installed
```

### Environment variable override

```bash
ECHOLOCK_SEQUENCE_BACKEND=fallback_bigru python -m echolock.train --config ...
```

## Config Hierarchy

```
configs/
  base/                    # Shared base configs (reference only)
    speechtokenizer.yaml   # Frontend settings
    model_mamba.yaml       # Mamba model template
    model_bigru.yaml       # BiGRU model template
  experiments/             # Complete experiment configs
    cvoicefake_mamba_2s.yaml
    cvoicefake_bigru_2s.yaml
    asvspoof_mamba_2s.yaml
    asvspoof_bigru_2s.yaml
    cross_domain_eval.yaml # Eval suite config
  *.yaml                   # Legacy configs (still valid)
```

Experiment configs in `configs/experiments/` are self-contained and include all settings. Base configs are for reference only — the current config loader doesn't support includes.

## Artifacts Structure

```
artifacts/
  experiments/             # New experiments go here
    cvoicefake_mamba_2s/
      checkpoint.pt
      metrics.json
      predictions.csv
      group_metrics.csv
  generalization_20260610_0100/  # Previous run (preserved)
  overnight_20260609_1600/       # Previous run (preserved)
```

## Domain-Balanced Sampling Options

The `DomainLabelBalancedBatchSampler` supports two modes:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `data.sampler` | `shuffle` | Set to `domain_label_balanced` to enable |
| `data.sampler_replacement` | `false` | `false` = exhaustion mode, `true` = cycling balanced |
| `data.steps_per_epoch` | `null` | Required when `replacement=true` |

Exhaustion mode (default): balanced batches until smallest group runs out.
Cycling mode: every batch covers all groups, runs for `steps_per_epoch` steps.

**Important constraint for cycling mode:** `batch_size` must be >= the number
of (domain, label) groups. With 2 domains x 2 labels = 4 groups, `batch_size`
must be at least 4. The sampler raises `ValueError` if this is violated.

## Analysis Pipeline

```bash
# Score analysis (transductive diagnostics — always available):
bash scripts/run_analysis_pipeline.sh

# Formal calibration requires per-model dev predictions:
bash scripts/run_analysis_pipeline.sh \
  --mamba-dev-predictions path/to/mamba_dev_predictions.csv \
  --bigru-dev-predictions path/to/bigru_dev_predictions.csv
```

**Important:** Each model must use its own dev predictions. Using one model's
dev predictions for another model is methodologically incorrect because:
- Dev predictions are checkpoint-specific outputs
- Different models have different score distributions
- Cross-model dev predictions would produce incorrect calibration

If only one model's dev predictions are available, you can run:
```bash
bash scripts/run_analysis_pipeline.sh \
  --mamba-dev-predictions path/to/mamba_dev_predictions.csv
```
This will run Mamba formal calibration and dev-fitted z-norm, while BiGRU
calibration is skipped (only transductive diagnostics available).

Without any `--dev-predictions`, calibration is skipped for both models.
Using eval predictions as dev is transductive and NOT valid for formal
report metrics — it is only useful as a smoke test.

## GPU Usage Reporting

When recording GPU usage in reports, distinguish:
- `gpu_samples`: raw nvidia-smi samples (all 5)
- `selected_gpu_indices`: which GPUs were selected
- `actual_cuda_visible_devices`: what CUDA_VISIBLE_DEVICES was set to

Do not claim "GPU X for training" unless CUDA_VISIBLE_DEVICES or equivalent confirms it.

## Key Constraints

1. **Don't overwrite existing artifacts.** New runs get new directories.
2. **Don't commit checkpoints, weights, or token cache.** These are in `.gitignore`.
3. **Don't commit `.secrets/`.** Use temporary netrc for pushing.
4. **Default to 2s input length.** 1s is insufficient for good performance.
5. **Default to BiGRU for simplicity.** Mamba shows no clear advantage on current data.
