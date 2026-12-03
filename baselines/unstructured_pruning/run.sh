#!/usr/bin/env bash
# Run Unstructured Magnitude Pruning on Warmup SFT checkpoint + unified eval.
# Usage:
#   bash baselines/unstructured_pruning/run.sh [GPU_ID] [PRUNE_RATIO] [DELTA] [WARMUP_CKPT]
# Example:
#   bash baselines/unstructured_pruning/run.sh 0 0.10 3
#   bash baselines/unstructured_pruning/run.sh 0 0.20 3
set -euo pipefail
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

GPU_ID="${1:-0}"
PRUNE_RATIO="${2:-0.10}"
DELTA="${3:-3}"
WARMUP_CKPT="${4:-/app/wwx/EasyGAD/checkpoints/te_old_st_Qwen2.5-0.5B_gamma0.5_delta3_new/warmup/global_step_1813/actor/huggingface}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${REPO_DIR}"

if [ -f "/app/wwx/miniconda3/etc/profile.d/conda.sh" ]; then
  # shellcheck disable=SC1091
  source "/app/wwx/miniconda3/etc/profile.d/conda.sh"
  conda activate wm
fi

RATIO_TAG="$(python -c "print(int(round(float('${PRUNE_RATIO}') * 100)))")"
EXP_NAME="bl_prune_${RATIO_TAG}pct_delta${DELTA}_warmup"
OUT_DIR="checkpoints/baselines/${EXP_NAME}"

echo "=== [Unstructured Pruning] ratio=${PRUNE_RATIO} delta=${DELTA} warmup=${WARMUP_CKPT} ==="
python baselines/unstructured_pruning/prune.py \
  --warmup-model "${WARMUP_CKPT}" \
  --output-dir "${OUT_DIR}" \
  --prune-ratio "${PRUNE_RATIO}" \
  --scope layer

echo "=== [Eval] ${EXP_NAME} on GPU ${GPU_ID} ==="
CUDA_VISIBLE_DEVICES="${GPU_ID}" python warmup_debias/common/eval_runner.py \
  --exp-name "${EXP_NAME}" \
  --hf-model "${OUT_DIR}/hf_model" \
  --eval-dir "${OUT_DIR}/eval" \
  --gamma 0.5 \
  --delta "${DELTA}"
