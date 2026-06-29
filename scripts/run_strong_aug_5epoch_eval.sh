#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$PROJECT_DIR"

PYTHON=".uv-venv-gpu/bin/python"
GPU="${CUDA_VISIBLE_DEVICES:-5}"
ARTIFACT="artifacts/strong_aug_5epoch_crossdomain_20260616"
CONFIG="configs/experiments/noise_aug_variants/strong_aug_5epoch.yaml"
CKPT="$ARTIFACT/strong_aug_5epoch/checkpoint.pt"
CORRUPTION_MANIFEST="artifacts/robustness_20260611_1011_fixed/corruption_manifest"

echo "=== Strong Aug 5-Epoch Eval Suite ==="
echo "GPU: $GPU"
echo "Checkpoint: $CKPT"
echo "Started: $(date -Iseconds)"

# D: Clean + Corruption eval
CORRUPTIONS=(clean noise_snr20 noise_snr10 noise_snr5 resample_8k dropout_1pct dropout_3pct clipping_mild)
EVAL_DIR="$ARTIFACT/evals"

for corr in "${CORRUPTIONS[@]}"; do
    MANIFEST="$CORRUPTION_MANIFEST/eval_${corr}.csv"
    OUT="$EVAL_DIR/$corr"
    if [ -f "$OUT/metrics.json" ]; then
        echo "  SKIP $corr (already done)"
    else
        mkdir -p "$OUT"
        echo "  Running $corr..."
        CUDA_VISIBLE_DEVICES=$GPU $PYTHON -m echolock.eval \
            --config "$CONFIG" \
            --checkpoint "$CKPT" \
            --manifest "$MANIFEST" \
            --out "$OUT" \
            > "$EVAL_DIR/log_${corr}.log" 2>&1
        echo "  Done $corr"
    fi
done

# Aggregate clean+corruption metrics
$PYTHON -c "
import json, os
out_dir = \"$EVAL_DIR\"
all_metrics = {}
for corr in \"${CORRUPTIONS[*]}\".split():
    mp = os.path.join(out_dir, corr, \"metrics.json\")
    if os.path.exists(mp):
        with open(mp) as f:
            all_metrics[corr] = json.load(f)
with open(os.path.join(out_dir, \"all_metrics.json\"), \"w\") as f:
    json.dump(all_metrics, f, indent=2)
print(f\"Wrote {out_dir}/all_metrics.json\")
"

# E: Cross-domain eval
echo "=== Cross-domain eval ==="
# ASVspoof-only
XD_DIR="$ARTIFACT/cross_domain"
ASVSPOOF_MANIFEST="data/mixed_domain/cvoice_asv_balanced_v1/eval_asvspoof.csv"
CVOICE_MANIFEST="data/mixed_domain/cvoice_asv_balanced_v1/eval_cvoicefake.csv"

for domain in asvspoof cvoicefake; do
    if [ "$domain" = "asvspoof" ]; then
        MANIFEST="$ASVSPOOF_MANIFEST"
    else
        MANIFEST="$CVOICE_MANIFEST"
    fi
    OUT="$XD_DIR/${domain}_only"
    if [ -f "$OUT/metrics.json" ]; then
        echo "  SKIP $domain (already done)"
    else
        mkdir -p "$OUT"
        echo "  Running $domain..."
        CUDA_VISIBLE_DEVICES=$GPU $PYTHON -m echolock.eval \
            --config "$CONFIG" \
            --checkpoint "$CKPT" \
            --manifest "$MANIFEST" \
            --out "$OUT" \
            > "$XD_DIR/log_${domain}.log" 2>&1
        echo "  Done $domain"
    fi
done

echo "=== All evals complete ==="
echo "Finished: $(date -Iseconds)"
