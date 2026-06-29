#!/bin/bash
# Post-training evaluation pipeline
# Usage: bash scripts/run_post_train_eval.sh
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${PROJECT_ROOT:-$(cd "${SCRIPT_DIR}/.." && pwd)}"
cd "${PROJECT_ROOT}"

# Source env.sh if it exists
ENV_SH="artifacts/real_protocol_gpu/env.sh"
if [ -f "${ENV_SH}" ]; then
    source "${ENV_SH}"
else
    echo "WARNING: ${ENV_SH} not found — proceeding without it." >&2
fi

TS="mixed_domain_20260610_1205"
BASE="artifacts/${TS}"
MAMBA_CKPT="${BASE}/mixed_mamba/checkpoint.pt"
BIGRU_CKPT="${BASE}/mixed_bigru/checkpoint.pt"
MAMBA_CFG="configs/experiments/mixed_domain_mamba_2s.yaml"
BIGRU_CFG="configs/experiments/mixed_domain_bigru_2s.yaml"
EVAL_DIR="${BASE}/evals"
LOG_DIR="${BASE}/logs"

mkdir -p ${EVAL_DIR} ${LOG_DIR}

echo "=== Waiting for checkpoints ==="
while [ ! -f "$MAMBA_CKPT" ]; do
    echo "Waiting for Mamba checkpoint... ($(date))"
    sleep 30
done
echo "Mamba checkpoint ready"

# Run eval suite for Mamba
echo "=== Running Mamba evals ==="
for pair in "mixed_mamba_on_cvoicefake:data/mixed_domain/cvoice_asv_balanced_v1/eval_cvoicefake.csv" \
            "mixed_mamba_on_asvspoof:data/mixed_domain/cvoice_asv_balanced_v1/eval_asvspoof.csv" \
            "mixed_mamba_on_combined:data/mixed_domain/cvoice_asv_balanced_v1/eval_combined.csv"; do
    NAME=$(echo $pair | cut -d: -f1)
    MANIFEST=$(echo $pair | cut -d: -f2)
    echo "  Running $NAME..."
    .uv-venv-gpu/bin/python -m echolock.eval \
        --config $MAMBA_CFG \
        --checkpoint $MAMBA_CKPT \
        --manifest $MANIFEST \
        --out ${EVAL_DIR}/${NAME} \
        > ${LOG_DIR}/eval_${NAME}.log 2>&1
    echo "  Done: $(cat ${EVAL_DIR}/${NAME}/metrics.json | .uv-venv-gpu/bin/python -c 'import json,sys; m=json.load(sys.stdin); print(f"acc={m[\"accuracy\"]:.4f} AUC={m[\"auc\"]:.4f} EER={m[\"eer\"]:.4f}")')"
done

# Wait for BiGRU
while [ ! -f "$BIGRU_CKPT" ]; do
    echo "Waiting for BiGRU checkpoint... ($(date))"
    sleep 30
done
echo "BiGRU checkpoint ready"

# Run eval suite for BiGRU
echo "=== Running BiGRU evals ==="
for pair in "mixed_bigru_on_cvoicefake:data/mixed_domain/cvoice_asv_balanced_v1/eval_cvoicefake.csv" \
            "mixed_bigru_on_asvspoof:data/mixed_domain/cvoice_asv_balanced_v1/eval_asvspoof.csv" \
            "mixed_bigru_on_combined:data/mixed_domain/cvoice_asv_balanced_v1/eval_combined.csv"; do
    NAME=$(echo $pair | cut -d: -f1)
    MANIFEST=$(echo $pair | cut -d: -f2)
    echo "  Running $NAME..."
    .uv-venv-gpu/bin/python -m echolock.eval \
        --config $BIGRU_CFG \
        --checkpoint $BIGRU_CKPT \
        --manifest $MANIFEST \
        --out ${EVAL_DIR}/${NAME} \
        > ${LOG_DIR}/eval_${NAME}.log 2>&1
    echo "  Done: $(cat ${EVAL_DIR}/${NAME}/metrics.json | .uv-venv-gpu/bin/python -c 'import json,sys; m=json.load(sys.stdin); print(f"acc={m[\"accuracy\"]:.4f} AUC={m[\"auc\"]:.4f} EER={m[\"eer\"]:.4f}")')"
done

echo "=== All evals complete ==="
echo "Results in ${EVAL_DIR}/"
