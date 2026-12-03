#!/usr/bin/env bash
# Run SIRA (ICML 2025): Step 1 Self-Information Rewrite -> Step 2 Standard Warmup SFT -> Step 3 Eval.
# Usage:
#   bash baselines/sira/run.sh [GPU_ID] [PERCENTILE] [DELTA] [REWRITE_MODEL]
# Example:
#   bash baselines/sira/run.sh 0 0.25 3
set -euo pipefail
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

GPU_ID="${1:-0}"
PCT="${2:-0.25}"
DELTA="${3:-3}"
REWRITE_MODEL="${4:-}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${REPO_DIR}"

if [ -f "/app/wwx/miniconda3/etc/profile.d/conda.sh" ]; then
  # shellcheck disable=SC1091
  source "/app/wwx/miniconda3/etc/profile.d/conda.sh"
  conda activate wm
fi

if [ "${DELTA}" = "6" ]; then
  TRAIN_IN="data/dolly15k_qwen2_5_14b_kgw_gamma0.5_delta6_train.parquet"
else
  TRAIN_IN="data/dolly15k_qwen2_5_14b_kgw_gamma0.5_delta3_newtrain.parquet"
fi

PCT_TAG="$(python -c "print(int(round(float('${PCT}') * 100)))")"
SCRUBBED_OUT="data/dolly15k_qwen2_5_14b_kgw_gamma0.5_delta${DELTA}_sira_p${PCT_TAG}_train.parquet"
EXP_NAME="bl_sira_p${PCT_TAG}_delta${DELTA}_sft"
OUT_DIR="checkpoints/baselines/${EXP_NAME}"

REWRITE_ARG=()
if [ -n "${REWRITE_MODEL}" ]; then
  REWRITE_ARG=(--rewrite-model "${REWRITE_MODEL}")
fi

echo "=== [SIRA Step 1/3] Self-Information Rewrite (GPU=${GPU_ID}, top-${PCT_TAG}%) ==="
CUDA_VISIBLE_DEVICES="${GPU_ID}" python baselines/sira/scrub_sira.py \
  --input "${TRAIN_IN}" \
  --output "${SCRUBBED_OUT}" \
  --surprisal-percentile "${PCT}" \
  "${REWRITE_ARG[@]}"

echo "=== [SIRA Step 2/3] Standard Warmup SFT on SIRA-scrubbed data ==="
CUDA_VISIBLE_DEVICES="${GPU_ID}" python warmup_debias/01_vanilla_sft_ctrl/train.py \
  --train-file "${SCRUBBED_OUT}" \
  --output-dir "${OUT_DIR}"

echo "=== [SIRA Step 3/3] Unified Dolly-500 & WM-Basin Evaluation ==="
CUDA_VISIBLE_DEVICES="${GPU_ID}" python warmup_debias/common/eval_runner.py \
  --exp-name "${EXP_NAME}" \
  --hf-model "${OUT_DIR}/hf_model" \
  --eval-dir "${OUT_DIR}/eval" \
  --gamma 0.5 \
  --delta "${DELTA}"
