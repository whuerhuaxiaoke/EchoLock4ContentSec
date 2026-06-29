#!/usr/bin/env bash
# Noise augmentation seed sweep & probability variant experiments
# Usage: CUDA_VISIBLE_DEVICES=4 bash scripts/run_noise_seed_sweep.sh
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$PROJECT_DIR"

PYTHON=".uv-venv-gpu/bin/python"
ARTIFACT_DIR="artifacts/research_round_20260612_noise_seed_sweep"
CORRUPTION_MANIFEST="artifacts/robustness_20260611_1011_fixed/corruption_manifest"
GPU="${CUDA_VISIBLE_DEVICES:-4}"
EPOCHS="${EPOCHS:-2}"

EXPERIMENTS=(
    "seed_20260612:configs/experiments/noise_aug_variants/seed_20260612.yaml"
    "seed_20260613:configs/experiments/noise_aug_variants/seed_20260613.yaml"
    "mild_aug:configs/experiments/noise_aug_variants/mild_aug.yaml"
    "strong_aug:configs/experiments/noise_aug_variants/strong_aug.yaml"
)

CORRUPTIONS=(clean noise_snr20 noise_snr10 noise_snr5 resample_8k dropout_1pct dropout_3pct clipping_mild)

echo "=== Noise Seed Sweep ==="
echo "GPU: $GPU"
echo "Epochs: $EPOCHS"
echo "Started: $(date -Iseconds)"
echo ""

for entry in "${EXPERIMENTS[@]}"; do
    NAME="${entry%%:*}"
    CONFIG="${entry##*:}"
    CKPT="$ARTIFACT_DIR/$NAME/checkpoint.pt"
    EVAL_DIR="$ARTIFACT_DIR/evals_$NAME"

    echo "=== Training: $NAME ==="
    echo "Config: $CONFIG"

    if [ -f "$CKPT" ]; then
        echo "  Checkpoint exists, skipping training"
    else
        CUDA_VISIBLE_DEVICES=$GPU $PYTHON -m echolock.train --config "$CONFIG"
    fi

    echo "=== Evaluating: $NAME ==="
    for corr in "${CORRUPTIONS[@]}"; do
        MANIFEST="$CORRUPTION_MANIFEST/eval_${corr}.csv"
        OUT="$EVAL_DIR/$corr"
        if [ -f "$OUT/metrics.json" ]; then
            echo "  SKIP $corr (already done)"
        else
            mkdir -p "$OUT"
            CUDA_VISIBLE_DEVICES=$GPU $PYTHON -m echolock.eval \
                --config "$CONFIG" \
                --checkpoint "$CKPT" \
                --manifest "$MANIFEST" \
                --out "$OUT" \
                > "$EVAL_DIR/log_${corr}.log" 2>&1
            echo "  Done $corr"
        fi
    done

    # Aggregate metrics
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
    echo ""
done

echo "=== All experiments complete ==="
echo "Finished: $(date -Iseconds)"
