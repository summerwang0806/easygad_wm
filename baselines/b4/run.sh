#!/usr/bin/env bash
# Run B4 (NAACL 2025): Step 1 Scrub training data -> Step 2 Standard Warmup SFT -> Step 3 Eval.
# Usage:
#   bash baselines/b4/run.sh [GPU_ID] [ALPHA] [DELTA] [WARMUP_PROXY_CKPT] [SEM_MODEL]
# Example:
#   bash baselines/b4/run.sh 0 1.0 3
set -euo pipefail
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

GPU_ID="${1:-0}"
ALPHA="${2:-1.0}"
DELTA="${3:-3}"
WARMUP_PROXY="${4:-/app/wwx/EasyGAD/checkpoints/te_old_st_Qwen2.5-0.5B_gamma0.5_delta3_new/warmup/global_step_1813/actor/huggingface}"
SEM_MODEL="${5:-}"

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

SCRUBBED_OUT="data/dolly15k_qwen2_5_14b_kgw_gamma0.5_delta${DELTA}_b4_a${ALPHA}_train.parquet"
EXP_NAME="bl_b4_a${ALPHA}_delta${DELTA}_sft"
OUT_DIR="checkpoints/baselines/${EXP_NAME}"

SEM_ARG=()
if [ -n "${SEM_MODEL}" ]; then
  SEM_ARG=(--sem-model "${SEM_MODEL}")
fi

echo "=== [B4 Step 1/3] Scrubbing watermarked parquet (GPU=${GPU_ID}, alpha=${ALPHA}) ==="
CUDA_VISIBLE_DEVICES="${GPU_ID}" python baselines/b4/scrub_b4.py \
  --input "${TRAIN_IN}" \
  --output "${SCRUBBED_OUT}" \
  --wm-proxy "${WARMUP_PROXY}" \
  --alpha "${ALPHA}" \
  "${SEM_ARG[@]}"

echo "=== [B4 Step 2/3] Standard Warmup SFT on B4-scrubbed data ==="
CUDA_VISIBLE_DEVICES="${GPU_ID}" python warmup_debias/01_vanilla_sft_ctrl/train.py \
  --train-file "${SCRUBBED_OUT}" \
  --output-dir "${OUT_DIR}"

echo "=== [B4 Step 3/3] Unified Dolly-500 & WM-Basin Evaluation ==="
CUDA_VISIBLE_DEVICES="${GPU_ID}" python warmup_debias/common/eval_runner.py \
  --exp-name "${EXP_NAME}" \
  --hf-model "${OUT_DIR}/hf_model" \
  --eval-dir "${OUT_DIR}/eval" \
  --gamma 0.5 \
  --delta "${DELTA}"
