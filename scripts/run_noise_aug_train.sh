#!/usr/bin/env bash
# Run noise augmentation training for BiGRU mixed-domain
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$PROJECT_DIR"

PYTHON=".uv-venv-gpu/bin/python"
CONFIG="configs/experiments/mixed_domain_bigru_2s_noise_aug.yaml"
OUT_DIR="artifacts/noise_aug_bigru_20260611/mixed_bigru_noise_aug"

echo "=== Noise Augmentation Training ==="
echo "Config: $CONFIG"
echo "GPU: ${CUDA_VISIBLE_DEVICES:-unset}"
echo "Started: $(date -Iseconds)"

$PYTHON -m echolock.train --config "$CONFIG"

echo "=== Training complete ==="
echo "Finished: $(date -Iseconds)"
