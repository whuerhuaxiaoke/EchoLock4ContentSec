#!/usr/bin/env bash
# Run corruption eval for all experiments in the sweep
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$PROJECT_DIR"

PYTHON=".uv-venv-gpu/bin/python"
ARTIFACT_DIR="artifacts/research_round_20260612_noise_seed_sweep"
CM="artifacts/robustness_20260611_1011_fixed/corruption_manifest"
CORRUPTIONS=(clean noise_snr20 noise_snr10 noise_snr5 resample_8k dropout_1pct dropout_3pct clipping_mild)

EXPERIMENTS=(
    "seed_20260612:configs/experiments/noise_aug_variants/seed_20260612.yaml"
    "seed_20260613:configs/experiments/noise_aug_variants/seed_20260613.yaml"
    "mild_aug:configs/experiments/noise_aug_variants/mild_aug.yaml"
    "strong_aug:configs/experiments/noise_aug_variants/strong_aug.yaml"
)

GPU="${CUDA_VISIBLE_DEVICES:-4}"

for entry in "${EXPERIMENTS[@]}"; do
    NAME="${entry%%:*}"
    CONFIG="${entry##*:}"
    CKPT="$ARTIFACT_DIR/$NAME/checkpoint.pt"
    EVAL_DIR="$ARTIFACT_DIR/evals_$NAME"

    if [ ! -f "$CKPT" ]; then
        echo "SKIP $NAME (no checkpoint)"
        continue
    fi

    echo "=== Evaluating $NAME ==="
    for corr in "${CORRUPTIONS[@]}"; do
        OUT="$EVAL_DIR/$corr"
        if [ -f "$OUT/metrics.json" ]; then
            echo "  SKIP $corr"
            continue
        fi
        mkdir -p "$OUT"
        CUDA_VISIBLE_DEVICES=$GPU $PYTHON -m echolock.eval \
            --config "$CONFIG" --checkpoint "$CKPT" \
            --manifest "$CM/eval_${corr}.csv" --out "$OUT" \
            > "$EVAL_DIR/log_${corr}.log" 2>&1
        echo "  Done $corr"
    done

    # Aggregate
    $PYTHON -c "
import json, os
base = \"$EVAL_DIR\"
all_metrics = {}
for corr in \"${CORRUPTIONS[*]}\".split():
    mp = os.path.join(base, corr, \"metrics.json\")
    if os.path.exists(mp):
        with open(mp) as f:
            all_metrics[corr] = json.load(f)
with open(os.path.join(base, \"all_metrics.json\"), \"w\") as f:
    json.dump(all_metrics, f, indent=2)
"
done
echo "ALL_EVALS_DONE"
