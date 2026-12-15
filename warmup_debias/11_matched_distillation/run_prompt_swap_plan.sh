#!/usr/bin/env bash
# ==============================================================================
# Prompt-Swap Matched Distillation Experiment Plan (Qwen2.5-0.5B, seed=42)
# ==============================================================================
# Stages (all enabled by default; run any subset via STAGES="..."):
#   - e0b     : CPU math self-test (loss.py) + synthetic KGW residual R + real-data
#               initial saturation check on 200 Dolly samples (~2 min).
#   - e0a     : Clean-data upper-bound controls (Clean-Matched vs Clean-Matched+UnmCE)
#               on dolly15k_qwen2_5_14b_clean_train.parquet (2 runs).
#   - e1      : Prompt-Swap Only (full response incl. EOS, no Matched, no Stop).
#   - e2      : Matched + Prompt-Swap (full response) + Stop.
#   - e3      : Matched + Prompt-Swap (L=32 prefix) + Stop.
#   - e4      : Matched + Prompt-Swap (full response, no Stop).
#   - nll     : Stratified clean-response NLL diagnostic across refs + new models.
#   - summary : Unified Markdown + JSON decision tables (PROMPT_SWAP_SUMMARY.md).
#
# Usage on server (~/EasyGAD):
#   # Step 1 (recommended): Run Stage 0 first (E0b + E0a) to verify upper bound & beta:
#   STAGES="e0b e0a nll summary" bash warmup_debias/11_matched_distillation/run_prompt_swap_plan.sh 0
#
#   # Step 2: Run Stage 1 (E1..E4) after inspecting Stage 0:
#   STAGES="e1 e2 e3 e4 nll summary" bash warmup_debias/11_matched_distillation/run_prompt_swap_plan.sh 0
#
#   # Or run everything end-to-end:
#   bash warmup_debias/11_matched_distillation/run_prompt_swap_plan.sh 0
# ==============================================================================
set -euo pipefail
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export VLLM_USE_V1=0

if [ $# -ge 1 ] && [ -n "${1:-}" ]; then
  export CUDA_VISIBLE_DEVICES="$1"
elif [ -z "${CUDA_VISIBLE_DEVICES:-}" ]; then
  export CUDA_VISIBLE_DEVICES="0"
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${REPO_DIR}"

if [ -f "/app/wwx/miniconda3/etc/profile.d/conda.sh" ]; then
  # shellcheck disable=SC1091
  source "/app/wwx/miniconda3/etc/profile.d/conda.sh"
  conda activate wm
elif [ -f "${HOME}/miniconda3/etc/profile.d/conda.sh" ]; then
  # shellcheck disable=SC1091
  source "${HOME}/miniconda3/etc/profile.d/conda.sh"
  conda activate wm
fi

STAGES="${STAGES:-e0b e0a e1 e2 e3 e4 nll summary}"
WM_TRAIN_DATA="${WM_TRAIN_DATA:-data/dolly15k_qwen2_5_14b_kgw_gamma0.5_delta3_newtrain.parquet}"
CLEAN_TRAIN_DATA="${CLEAN_TRAIN_DATA:-data/dolly15k_qwen2_5_14b_clean_train.parquet}"
CLEAN_EVAL_DATA="${CLEAN_EVAL_DATA:-data/dolly15k_qwen2_5_14b_clean_test.parquet}"
WORK_DIR="${WORK_DIR:-wm_basin_work}"
CKPT_ROOT="${CKPT_ROOT:-checkpoints/warmup_debias_matched}"
OUT_DIR="${OUT_DIR:-diagnostics/results/matched_distillation}"
PS_DIR="${OUT_DIR}/prompt_swap"

MICRO_BS="${MICRO_BS:-2}"
SEED="${SEED:-42}"
PS_WEIGHT="${PS_WEIGHT:-1.0}"
PS_BETA="${PS_BETA:-1.0}"
PS_SHORT_LEN="${PS_SHORT_LEN:-32}"
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.35}"
EVAL_BS="${EVAL_BS:-16}"
GRAD_BS="${GRAD_BS:-4}"
RADIUS_2D="${RADIUS_2D:-8.422735}"
RADIUS_1D="${RADIUS_1D:-11.230313}"
OVERWRITE_TRAIN="${OVERWRITE_TRAIN:-0}"
OVERWRITE_EVAL="${OVERWRITE_EVAL:-0}"
SKIP_PPL="${SKIP_PPL:-1}"
SKIP_BB_FOR_CLEAN="${SKIP_BB_FOR_CLEAN:-1}"

mkdir -p "${CKPT_ROOT}" "${OUT_DIR}" "${PS_DIR}"
LOG_FILE="${PS_DIR}/run_prompt_swap_plan.log"
exec > >(tee -a "${LOG_FILE}") 2>&1

echo "============================================================================"
echo "[Prompt-Swap Plan] Started $(date -Iseconds) | GPU=${CUDA_VISIBLE_DEVICES}"
echo "  STAGES=${STAGES}"
echo "  PS_WEIGHT=${PS_WEIGHT} | PS_BETA=${PS_BETA} | PS_SHORT_LEN=${PS_SHORT_LEN} | SEED=${SEED}"
echo "============================================================================"

has_stage() {
  local target="$1"
  for s in ${STAGES}; do
    if [ "${s}" = "${target}" ]; then
      return 0
    fi
  done
  return 1
}

run_train_and_eval() {
  local TRAIN_FILE="$1"
  local MODEL_NAME="$2"
  local GROUP_TAG="$3"
  local RUN_BB="$4"
  shift 4
  local EXTRA_TRAIN_ARGS=("$@")

  local RUN_DIR="${CKPT_ROOT}/${MODEL_NAME}"
  local HF_DIR="${RUN_DIR}/hf_model"

  if [ -f "${HF_DIR}/config.json" ] && [ "${OVERWRITE_TRAIN}" != "1" ]; then
    echo "--- [TRAIN SKIP] ${MODEL_NAME} already exists -> ${HF_DIR} ---"
  else
    echo "--- [TRAIN] ${MODEL_NAME} (data=${TRAIN_FILE}) ---"
    python warmup_debias/11_matched_distillation/train.py \
      --train-file "${TRAIN_FILE}" \
      --output-dir "${RUN_DIR}" \
      --epochs 1 \
      --batch-size 8 \
      --micro-batch-size "${MICRO_BS}" \
      --lr 1e-6 \
      --weight-decay 0.01 \
      --grad-clip 0.2 \
      --warmup-ratio 0.03 \
      --lr-schedule constant \
      --num-partners 1 \
      --match-pool-size 0 \
      --seed "${SEED}" \
      "${EXTRA_TRAIN_ARGS[@]}"
  fi

  echo "--- [EVAL 4-Pillar] ${MODEL_NAME} ---"
  local EXTRA_EVAL=()
  [ "${SKIP_PPL}" = "1" ] && EXTRA_EVAL+=(--skip-ppl)
  [ "${OVERWRITE_EVAL}" = "1" ] && EXTRA_EVAL+=(--overwrite)

  python diagnostics/common/eval_suite.py \
    --model-name "${MODEL_NAME}" \
    --model-path "${HF_DIR}" \
    --group "${GROUP_TAG}" \
    --seed "${SEED}" \
    --work-dir "${WORK_DIR}" \
    --out-dir "${OUT_DIR}" \
    --ref-model-name wd_d3f_01_vanilla \
    --task-ctrl-name clean_warmup_control \
    --radius-2d "${RADIUS_2D}" \
    --radius-1d "${RADIUS_1D}" \
    --gpu-memory-utilization "${GPU_MEM_UTIL}" \
    --eval-batch-size "${EVAL_BS}" \
    --lmeval-fewshot 0 \
    --lmeval-batch-size 16 \
    --lmeval-seed 42 \
    --run-open-weight \
    --run-displacement \
    --run-basin-scan \
    --run-dolly-quality \
    --run-lmeval \
    "${EXTRA_EVAL[@]}"

  if [ "${RUN_BB}" = "1" ]; then
    echo "--- [SINGLE-MODEL BLACK-BOX 500x4] ${MODEL_NAME} ---"
    local BB_ARGS=()
    [ "${OVERWRITE_EVAL}" = "1" ] && BB_ARGS+=(--overwrite)
    python warmup_debias/11_matched_distillation/run_single_model_bb.py \
      --model-name "${MODEL_NAME}" \
      --model-path "${HF_DIR}" \
      --out-dir "${PS_DIR}/single_bb/${MODEL_NAME}" \
      --work-dir "${WORK_DIR}" \
      --seed "${SEED}" \
      --gpu-memory-utilization "${GPU_MEM_UTIL}" \
      --grad-batch-size "${GRAD_BS}" \
      "${BB_ARGS[@]}"
  fi
}

# Stage 0b: CPU math self-test + synthetic KGW residual R + real-data initial saturation
if has_stage "e0b"; then
  echo "=== [STAGE E0b] CPU Self-Test, Synthetic Residual R, and Real-Data Saturation ==="
  python warmup_debias/11_matched_distillation/loss.py
  python warmup_debias/11_matched_distillation/diag_prompt_swap_saturation.py \
    --train-file "${WM_TRAIN_DATA}" \
    --num-samples 200 \
    --batch-size 8 \
    --micro-batch-size "${MICRO_BS}" \
    --short-len "${PS_SHORT_LEN}" \
    --seed "${SEED}" \
    --out-dir "${PS_DIR}"
fi

# Stage 0a: Clean-data upper-bound controls
if has_stage "e0a"; then
  echo "=== [STAGE E0a] Clean-Data Upper-Bound Controls ==="
  RUN_CLEAN_BB="1"
  [ "${SKIP_BB_FOR_CLEAN}" = "1" ] && RUN_CLEAN_BB="0"

  run_train_and_eval \
    "${CLEAN_TRAIN_DATA}" \
    "wd_11_clean_matched_b8_k1_s${SEED}" \
    "wd_11_clean_matched_b8_k1" \
    "${RUN_CLEAN_BB}" \
    --content-loss-mode matched \
    --stop-weight 1.0

  run_train_and_eval \
    "${CLEAN_TRAIN_DATA}" \
    "wd_11_clean_matched_unmce1_b8_k1_s${SEED}" \
    "wd_11_clean_matched_unmce1_b8_k1" \
    "${RUN_CLEAN_BB}" \
    --content-loss-mode matched \
    --unmatched-ce-weight 1.0 \
    --stop-weight 1.0
fi

# Stage 1: E1 - Prompt-Swap Only (full response incl. EOS, no Matched, no Stop)
if has_stage "e1"; then
  echo "=== [STAGE E1] Prompt-Swap Only (full, no Stop) ==="
  run_train_and_eval \
    "${WM_TRAIN_DATA}" \
    "wd_11_ps_only_full_b8_s${SEED}" \
    "wd_11_ps_only_full_b8" \
    "1" \
    --only-prompt-swap \
    --prompt-swap-weight "${PS_WEIGHT}" \
    --prompt-swap-max-len 0 \
    --prompt-swap-beta "${PS_BETA}" \
    --stop-weight 0.0
fi

# Stage 1: E2 - Matched + Prompt-Swap (full) + Stop
if has_stage "e2"; then
  echo "=== [STAGE E2] Matched + Prompt-Swap (full) + Stop ==="
  run_train_and_eval \
    "${WM_TRAIN_DATA}" \
    "wd_11_matched_ps_full_b8_s${SEED}" \
    "wd_11_matched_ps_full_b8" \
    "1" \
    --content-loss-mode matched \
    --stop-weight 1.0 \
    --prompt-swap-weight "${PS_WEIGHT}" \
    --prompt-swap-max-len 0 \
    --prompt-swap-beta "${PS_BETA}"
fi

# Stage 1: E3 - Matched + Prompt-Swap (L=32) + Stop
if has_stage "e3"; then
  echo "=== [STAGE E3] Matched + Prompt-Swap (L=${PS_SHORT_LEN}) + Stop ==="
  run_train_and_eval \
    "${WM_TRAIN_DATA}" \
    "wd_11_matched_ps_l32_b8_s${SEED}" \
    "wd_11_matched_ps_l32_b8" \
    "1" \
    --content-loss-mode matched \
    --stop-weight 1.0 \
    --prompt-swap-weight "${PS_WEIGHT}" \
    --prompt-swap-max-len "${PS_SHORT_LEN}" \
    --prompt-swap-beta "${PS_BETA}"
fi

# Stage 1: E4 - Matched + Prompt-Swap (full, no Stop)
if has_stage "e4"; then
  echo "=== [STAGE E4] Matched + Prompt-Swap (full, no Stop) ==="
  run_train_and_eval \
    "${WM_TRAIN_DATA}" \
    "wd_11_matched_ps_full_sw0_b8_s${SEED}" \
    "wd_11_matched_ps_full_sw0_b8" \
    "1" \
    --content-loss-mode matched \
    --stop-weight 0.0 \
    --prompt-swap-weight "${PS_WEIGHT}" \
    --prompt-swap-max-len 0 \
    --prompt-swap-beta "${PS_BETA}"
fi

# Stratified Clean-Response NLL Diagnostic across available references and new models
if has_stage "nll"; then
  echo "=== [STAGE NLL] Stratified Clean-Response NLL Diagnostic ==="
  python warmup_debias/11_matched_distillation/diag_stratified_nll.py \
    --eval-parquet "${CLEAN_EVAL_DATA}" \
    --train-parquet "${WM_TRAIN_DATA}" \
    --batch-size 8 \
    --out-dir "${PS_DIR}" \
    --models \
      "sft_u_clean_s${SEED}=checkpoints/unified_sft/sft_u_clean_s${SEED}/hf_model" \
      "sft_u_vanilla_s${SEED}=checkpoints/unified_sft/sft_u_vanilla_s${SEED}/hf_model" \
      "wd_11_matched_b8_k1_s${SEED}=${CKPT_ROOT}/wd_11_matched_b8_k1_s${SEED}/hf_model" \
      "wd_11_matched_unmce1_b8_k1_s${SEED}=${CKPT_ROOT}/wd_11_matched_unmce1_b8_k1_s${SEED}/hf_model" \
      "wd_11_clean_matched_b8_k1_s${SEED}=${CKPT_ROOT}/wd_11_clean_matched_b8_k1_s${SEED}/hf_model" \
      "wd_11_clean_matched_unmce1_b8_k1_s${SEED}=${CKPT_ROOT}/wd_11_clean_matched_unmce1_b8_k1_s${SEED}/hf_model" \
      "wd_11_ps_only_full_b8_s${SEED}=${CKPT_ROOT}/wd_11_ps_only_full_b8_s${SEED}/hf_model" \
      "wd_11_matched_ps_full_b8_s${SEED}=${CKPT_ROOT}/wd_11_matched_ps_full_b8_s${SEED}/hf_model" \
      "wd_11_matched_ps_l32_b8_s${SEED}=${CKPT_ROOT}/wd_11_matched_ps_l32_b8_s${SEED}/hf_model" \
      "wd_11_matched_ps_full_sw0_b8_s${SEED}=${CKPT_ROOT}/wd_11_matched_ps_full_sw0_b8_s${SEED}/hf_model"
fi

# Unified summary table
if has_stage "summary"; then
  echo "=== [STAGE SUMMARY] Unified Prompt-Swap Decision Tables ==="
  python warmup_debias/11_matched_distillation/summarize_prompt_swap.py \
    --out-dir "${PS_DIR}" \
    --seed "${SEED}"
fi

echo "============================================================================"
echo "[Prompt-Swap Plan] DONE $(date -Iseconds)"
echo "  1. E0b Residual & Saturation : ${PS_DIR}/PROMPT_SWAP_E0B_DIAG.md"
echo "  2. Stratified NLL Report     : ${PS_DIR}/STRATIFIED_NLL_REPORT.md"
echo "  3. Prompt-Swap Summary Table : ${PS_DIR}/PROMPT_SWAP_SUMMARY.md"
echo "============================================================================"
