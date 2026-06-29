#!/bin/bash
# Analysis pipeline: calibration + score sanity after evals complete
#
# Usage:
#   bash scripts/run_analysis_pipeline.sh \
#     [--mamba-dev-predictions PATH] \
#     [--bigru-dev-predictions PATH]
#
# If a model's dev predictions are not given, that model's calibration is
# SKIPPED and only score_analysis (transductive diagnostics) runs for that
# model.  Using eval predictions as dev is explicitly forbidden for formal
# reports — it is only valid as a smoke test.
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

# Parse optional per-model dev predictions
MAMBA_DEV_PRED=""
BIGRU_DEV_PRED=""
while [[ $# -gt 0 ]]; do
    case "$1" in
        --mamba-dev-predictions) MAMBA_DEV_PRED="$2"; shift 2 ;;
        --bigru-dev-predictions) BIGRU_DEV_PRED="$2"; shift 2 ;;
        *) echo "Unknown arg: $1" >&2; exit 1 ;;
    esac
done

TS="mixed_domain_20260610_1205"
BASE="artifacts/${TS}"
EVAL_DIR="${BASE}/evals"

echo "=== Waiting for all evals to complete ==="
for name in mixed_mamba_on_cvoicefake mixed_mamba_on_asvspoof mixed_mamba_on_combined \
            mixed_bigru_on_cvoicefake mixed_bigru_on_asvspoof mixed_bigru_on_combined; do
    while [ ! -f "${EVAL_DIR}/${name}/metrics.json" ]; do
        echo "Waiting for ${name}... ($(date))"
        sleep 30
    done
    echo "Ready: ${name}"
done

echo "=== Running calibration ==="
if [ -n "${MAMBA_DEV_PRED}" ]; then
    echo "Running Mamba formal calibration with dev predictions: ${MAMBA_DEV_PRED}"
    .uv-venv-gpu/bin/python scripts/calibrate_and_eval.py \
        --dev-predictions "${MAMBA_DEV_PRED}" \
        --eval-predictions \
            "cvoicefake:${EVAL_DIR}/mixed_mamba_on_cvoicefake/predictions.csv" \
            "asvspoof:${EVAL_DIR}/mixed_mamba_on_asvspoof/predictions.csv" \
            "combined:${EVAL_DIR}/mixed_mamba_on_combined/predictions.csv" \
        --out-dir ${BASE}/calibration/mamba \
        --metric f1
else
    echo "WARNING: No --mamba-dev-predictions provided." >&2
    echo "  Mamba calibration is SKIPPED.  To run formal calibration, supply a" >&2
    echo "  real dev-set predictions CSV via --mamba-dev-predictions." >&2
    echo "  (Using eval predictions as dev is transductive and NOT valid" >&2
    echo "   for formal report metrics.)" >&2
fi

if [ -n "${BIGRU_DEV_PRED}" ]; then
    echo "Running BiGRU formal calibration with dev predictions: ${BIGRU_DEV_PRED}"
    .uv-venv-gpu/bin/python scripts/calibrate_and_eval.py \
        --dev-predictions "${BIGRU_DEV_PRED}" \
        --eval-predictions \
            "cvoicefake:${EVAL_DIR}/mixed_bigru_on_cvoicefake/predictions.csv" \
            "asvspoof:${EVAL_DIR}/mixed_bigru_on_asvspoof/predictions.csv" \
            "combined:${EVAL_DIR}/mixed_bigru_on_combined/predictions.csv" \
        --out-dir ${BASE}/calibration/bigru \
        --metric f1
else
    echo "WARNING: No --bigru-dev-predictions provided." >&2
    echo "  BiGRU calibration is SKIPPED.  To run formal calibration, supply a" >&2
    echo "  real dev-set predictions CSV via --bigru-dev-predictions." >&2
    echo "  (Using eval predictions as dev is transductive and NOT valid" >&2
    echo "   for formal report metrics.)" >&2
fi

echo "=== Running score analysis ==="
# Per-model score analysis with respective dev predictions
if [ -n "${MAMBA_DEV_PRED}" ]; then
    echo "Running Mamba score analysis with dev-fitted z-norm"
    .uv-venv-gpu/bin/python scripts/score_analysis.py \
        --predictions \
            ${EVAL_DIR}/mixed_mamba_on_cvoicefake/predictions.csv \
            ${EVAL_DIR}/mixed_mamba_on_asvspoof/predictions.csv \
            ${EVAL_DIR}/mixed_mamba_on_combined/predictions.csv \
        --dev-predictions "${MAMBA_DEV_PRED}" \
        --out-csv ${BASE}/analysis/score_summary_mamba.csv
else
    echo "Running Mamba score analysis (transductive diagnostics only)"
    .uv-venv-gpu/bin/python scripts/score_analysis.py \
        --predictions \
            ${EVAL_DIR}/mixed_mamba_on_cvoicefake/predictions.csv \
            ${EVAL_DIR}/mixed_mamba_on_asvspoof/predictions.csv \
            ${EVAL_DIR}/mixed_mamba_on_combined/predictions.csv \
        --out-csv ${BASE}/analysis/score_summary_mamba.csv
fi

if [ -n "${BIGRU_DEV_PRED}" ]; then
    echo "Running BiGRU score analysis with dev-fitted z-norm"
    .uv-venv-gpu/bin/python scripts/score_analysis.py \
        --predictions \
            ${EVAL_DIR}/mixed_bigru_on_cvoicefake/predictions.csv \
            ${EVAL_DIR}/mixed_bigru_on_asvspoof/predictions.csv \
            ${EVAL_DIR}/mixed_bigru_on_combined/predictions.csv \
        --dev-predictions "${BIGRU_DEV_PRED}" \
        --out-csv ${BASE}/analysis/score_summary_bigru.csv
else
    echo "Running BiGRU score analysis (transductive diagnostics only)"
    .uv-venv-gpu/bin/python scripts/score_analysis.py \
        --predictions \
            ${EVAL_DIR}/mixed_bigru_on_cvoicefake/predictions.csv \
            ${EVAL_DIR}/mixed_bigru_on_asvspoof/predictions.csv \
            ${EVAL_DIR}/mixed_bigru_on_combined/predictions.csv \
        --out-csv ${BASE}/analysis/score_summary_bigru.csv
fi

# Generate combined summary if both exist
if [ -f "${BASE}/analysis/score_summary_mamba.csv" ] && [ -f "${BASE}/analysis/score_summary_bigru.csv" ]; then
    echo "Generating combined score summary"
    head -1 "${BASE}/analysis/score_summary_mamba.csv" > "${BASE}/analysis/score_summary.csv"
    tail -n +2 "${BASE}/analysis/score_summary_mamba.csv" >> "${BASE}/analysis/score_summary.csv"
    tail -n +2 "${BASE}/analysis/score_summary_bigru.csv" >> "${BASE}/analysis/score_summary.csv"
fi

echo "=== Analysis complete ==="
