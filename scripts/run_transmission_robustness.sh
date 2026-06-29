#!/usr/bin/env bash
# Reusable runner for transmission robustness benchmark.
# Usage:
#   bash scripts/run_transmission_robustness.sh [--gpu N]
#
# If --gpu is not specified, performs GPU preflight (5x nvidia-smi sampling)
# and selects the most idle GPU.

set -euo pipefail

# Auto-detect project directory (parent of scripts/)
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$PROJECT_DIR"

# Parse arguments
GPU=""
while [[ $# -gt 0 ]]; do
    case $1 in
        --gpu)
            GPU="$2"
            shift 2
            ;;
        *)
            echo "Unknown argument: $1"
            exit 1
            ;;
    esac
done

# Timestamp for artifact
TS="$(date +%Y%m%d_%H%M)"
ARTIFACT_DIR="artifacts/robustness_${TS}_fixed"
mkdir -p "$ARTIFACT_DIR"

# GPU preflight
if [[ -z "$GPU" ]]; then
    echo "=== GPU Preflight (5 samples) ==="
    PREFLIGHT_FILE="$ARTIFACT_DIR/preflight_gpu_samples.txt"
    for i in $(seq 1 5); do
        echo "--- Sample $i at $(date -Iseconds) ---" | tee -a "$PREFLIGHT_FILE"
        nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu --format=csv,noheader | tee -a "$PREFLIGHT_FILE"
        if [[ $i -lt 5 ]]; then
            sleep 2
        fi
    done

    # Select GPU with lowest memory usage
    GPU=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | \
          sort -t',' -k2 -n | head -1 | cut -d',' -f1 | tr -d ' ')
    echo "Selected GPU: $GPU"
    echo "Selected GPU: $GPU" >> "$PREFLIGHT_FILE"
else
    echo "Using specified GPU: $GPU"
fi

# Checkpoints
MAMBA_CKPT="artifacts/mixed_domain_20260610_1205/mixed_mamba/checkpoint.pt"
BIGRU_CKPT="artifacts/mixed_domain_20260610_1205/mixed_bigru/checkpoint.pt"
MAMBA_CONFIG="configs/experiments/mixed_domain_mamba_2s.yaml"
BIGRU_CONFIG="configs/experiments/mixed_domain_bigru_2s.yaml"
MANIFEST="data/mixed_domain/cvoice_asv_balanced_v1/eval_combined.csv"

# Verify checkpoints exist
for f in "$MAMBA_CKPT" "$BIGRU_CKPT" "$MAMBA_CONFIG" "$BIGRU_CONFIG" "$MANIFEST"; do
    if [[ ! -f "$f" ]]; then
        echo "ERROR: Missing $f"
        exit 1
    fi
done

PYTHON=".uv-venv-gpu/bin/python"

# Step 1: Build corrupted eval
echo "=== Step 1: Build corrupted eval manifests ==="
$PYTHON scripts/build_corrupted_eval.py \
    --manifest "$MANIFEST" \
    --out-dir "$ARTIFACT_DIR/corruption_manifest" \
    --audio-out-dir "$ARTIFACT_DIR/corrupted_audio" \
    --subset-per-domain-label 100 \
    --corruptions clean,resample_8k,noise_snr20,noise_snr10,noise_snr5,dropout_1pct,dropout_3pct,clipping_mild \
    --seed 20260612

# Step 2: Run evals
echo "=== Step 2: Run robustness evals ==="
$PYTHON scripts/run_robustness_eval.py \
    --manifest-dir "$ARTIFACT_DIR/corruption_manifest" \
    --mamba-checkpoint "$MAMBA_CKPT" \
    --bigru-checkpoint "$BIGRU_CKPT" \
    --mamba-config "$MAMBA_CONFIG" \
    --bigru-config "$BIGRU_CONFIG" \
    --out-dir "$ARTIFACT_DIR/evals" \
    --gpu "$GPU"

# Step 3: Analyze
echo "=== Step 3: Analyze results ==="
$PYTHON scripts/analyze_robustness.py \
    --eval-dir "$ARTIFACT_DIR/evals" \
    --out-dir "$ARTIFACT_DIR/analysis"

# Save state
cat > "$ARTIFACT_DIR/state.json" << STATE_EOF
{
  "status": "completed",
  "started_at": "$(date -Iseconds)",
  "commit": "$(git rev-parse --short HEAD)",
  "host": "$(hostname)",
  "selected_gpu": $GPU,
  "corruption_matrix": ["clean", "resample_8k", "noise_snr20", "noise_snr10", "noise_snr5", "dropout_1pct", "dropout_3pct", "clipping_mild"],
  "data_subset": 400,
  "total_corrupted_samples": 3200,
  "fixes_applied": [
    "resample_8k round-trip (sr->8000->sr) with length preservation",
    "stable deterministic seed offsets (no hash randomization)",
    "num_samples field fix in analysis",
    "fail-fast on eval subprocess errors",
    "GPU preflight with 5 samples saved"
  ]
}
STATE_EOF

echo "=== Done ==="
echo "Artifact: $ARTIFACT_DIR"
echo "State: $ARTIFACT_DIR/state.json"
