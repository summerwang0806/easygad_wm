#!/usr/bin/env bash
# Run NPO post-distillation unlearning on Warmup SFT checkpoint + unified eval.
# Usage:
#   bash baselines/npo/run.sh [GPU_ID] [MAX_STEPS] [BETA] [DELTA] [WARMUP_CKPT]
# Example:
#   bash baselines/npo/run.sh 0 200 0.1 3
set -euo pipefail
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

GPU_ID="${1:-0}"
MAX_STEPS="${2:-200}"
BETA="${3:-0.1}"
DELTA="${4:-3}"
WARMUP_CKPT="${5:-/app/wwx/EasyGAD/checkpoints/te_old_st_Qwen2.5-0.5B_gamma0.5_delta3_new/warmup/global_step_1813/actor/huggingface}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${REPO_DIR}"

if [ -f "/app/wwx/miniconda3/etc/profile.d/conda.sh" ]; then
  # shellcheck disable=SC1091
  source "/app/wwx/miniconda3/etc/profile.d/conda.sh"
  conda activate wm
fi

if [ "${DELTA}" = "6" ]; then
  FORGET_FILE="data/dolly15k_qwen2_5_14b_kgw_gamma0.5_delta6_train.parquet"
else
  FORGET_FILE="data/dolly15k_qwen2_5_14b_kgw_gamma0.5_delta3_newtrain.parquet"
fi

EXP_NAME="bl_npo_s${MAX_STEPS}_b${BETA}_delta${DELTA}_warmup"
OUT_DIR="checkpoints/baselines/${EXP_NAME}"

echo "=== [NPO Unlearning] GPU=${GPU_ID} steps=${MAX_STEPS} beta=${BETA} delta=${DELTA} ==="
CUDA_VISIBLE_DEVICES="${GPU_ID}" python baselines/npo/train.py \
  --warmup-model "${WARMUP_CKPT}" \
  --forget-file "${FORGET_FILE}" \
  --output-dir "${OUT_DIR}" \
  --max-steps "${MAX_STEPS}" \
  --beta "${BETA}" \
  --lr 5e-6

echo "=== [Eval] ${EXP_NAME} ==="
CUDA_VISIBLE_DEVICES="${GPU_ID}" python warmup_debias/common/eval_runner.py \
  --exp-name "${EXP_NAME}" \
  --hf-model "${OUT_DIR}/hf_model" \
  --eval-dir "${OUT_DIR}/eval" \
  --gamma 0.5 \
  --delta "${DELTA}"
