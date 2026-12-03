#!/usr/bin/env bash
# Run Label Smoothing SFT baseline + unified Dolly/WM-Basin evaluation.
# Usage:
#   bash baselines/label_smoothing/run.sh [GPU_ID] [EPS] [DELTA]
# Example:
#   bash baselines/label_smoothing/run.sh 0 0.1 3
set -euo pipefail
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

GPU_ID="${1:-0}"
EPS="${2:-0.1}"
DELTA="${3:-3}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${REPO_DIR}"

if [ -f "/app/wwx/miniconda3/etc/profile.d/conda.sh" ]; then
  # shellcheck disable=SC1091
  source "/app/wwx/miniconda3/etc/profile.d/conda.sh"
  conda activate wm
fi

if [ "${DELTA}" = "6" ]; then
  TRAIN_FILE="data/dolly15k_qwen2_5_14b_kgw_gamma0.5_delta6_train.parquet"
else
  TRAIN_FILE="data/dolly15k_qwen2_5_14b_kgw_gamma0.5_delta3_newtrain.parquet"
fi

EXP_NAME="bl_label_smoothing_eps${EPS}_delta${DELTA}"
OUT_DIR="checkpoints/baselines/${EXP_NAME}"

echo "=== [Label Smoothing] GPU=${GPU_ID} eps=${EPS} delta=${DELTA} ==="
CUDA_VISIBLE_DEVICES="${GPU_ID}" python baselines/label_smoothing/train.py \
  --train-file "${TRAIN_FILE}" \
  --output-dir "${OUT_DIR}" \
  --label-smoothing "${EPS}"

echo "=== [Eval] ${EXP_NAME} ==="
CUDA_VISIBLE_DEVICES="${GPU_ID}" python warmup_debias/common/eval_runner.py \
  --exp-name "${EXP_NAME}" \
  --hf-model "${OUT_DIR}/hf_model" \
  --eval-dir "${OUT_DIR}/eval" \
  --gamma 0.5 \
  --delta "${DELTA}"
