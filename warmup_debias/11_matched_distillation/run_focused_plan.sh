#!/usr/bin/env bash
# ==============================================================================
# Focused 4-Item Execution Plan (Qwen2.5-0.5B, seed=42, B=8, K=1, lr=1e-6)
# ==============================================================================
# Runs ONLY the 4 prioritized items to finalize the core method before 50-model
# or higher-order experiments:
#   1. `diag`         : Zero-training stratified NLL (length + freq) & EOS diag
#                       on existing 6 checkpoints (Base, Clean, Vanilla, M1,
#                       M1+M2 B8 P128, M1+M2 B16 P256 K4).
#   2. `no_stop`      : Train & eval M1 w/o Stop Loss (--stop-weight 0).
#   3. `masked_sft`   : Train & eval Pair-Weighted Masked SFT
#                       (--content-loss-mode pair_weighted_ce --stop-weight 1).
#   4. `unmatched_ce` : Train & eval M1 + Unmatched CE
#                       (--content-loss-mode matched --unmatched-ce-weight 1).
#   +  `summary`      : Single-model black-box (500x4) + unified decision tables.
#
# Usage on server (~/EasyGAD):
#   bash warmup_debias/11_matched_distillation/run_focused_plan.sh 0
#   # Or run a subset of stages:
#   STAGES="diag" bash warmup_debias/11_matched_distillation/run_focused_plan.sh 0
#   STAGES="no_stop masked_sft unmatched_ce summary" bash warmup_debias/11_matched_distillation/run_focused_plan.sh 0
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

STAGES="${STAGES:-diag no_stop masked_sft unmatched_ce summary}"
TRAIN_DATA="${TRAIN_DATA:-data/dolly15k_qwen2_5_14b_kgw_gamma0.5_delta3_newtrain.parquet}"
CLEAN_EVAL_DATA="${CLEAN_EVAL_DATA:-data/dolly15k_qwen2_5_14b_clean_test.parquet}"
WORK_DIR="${WORK_DIR:-wm_basin_work}"
CKPT_ROOT="${CKPT_ROOT:-checkpoints/warmup_debias_matched}"
OUT_DIR="${OUT_DIR:-diagnostics/results/matched_distillation}"
FOCUSED_DIR="${OUT_DIR}/focused_ablation"

MICRO_BS="${MICRO_BS:-2}"
SEED="${SEED:-42}"
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.35}"
EVAL_BS="${EVAL_BS:-16}"
GRAD_BS="${GRAD_BS:-4}"
RADIUS_2D="${RADIUS_2D:-8.422735}"
RADIUS_1D="${RADIUS_1D:-11.230313}"
OVERWRITE_TRAIN="${OVERWRITE_TRAIN:-0}"
OVERWRITE_EVAL="${OVERWRITE_EVAL:-0}"
SKIP_PPL="${SKIP_PPL:-1}"
ALSO_BB_EXISTING="${ALSO_BB_EXISTING:-1}"

mkdir -p "${CKPT_ROOT}" "${OUT_DIR}" "${FOCUSED_DIR}"
LOG_FILE="${FOCUSED_DIR}/run_focused_plan.log"
exec > >(tee -a "${LOG_FILE}") 2>&1

echo "============================================================================"
echo "[Focused Plan] Started $(date -Iseconds) | GPU=${CUDA_VISIBLE_DEVICES}"
echo "  STAGES=${STAGES}"
echo "============================================================================"

echo "--- [Pre-Check] CPU Mathematical Self-Test (loss.py) ---"
python warmup_debias/11_matched_distillation/loss.py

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
  local MODEL_NAME="$1"
  local GROUP_TAG="$2"
  shift 2
  local EXTRA_TRAIN_ARGS=("$@")

  local RUN_DIR="${CKPT_ROOT}/${MODEL_NAME}"
  local HF_DIR="${RUN_DIR}/hf_model"

  if [ -f "${HF_DIR}/config.json" ] && [ "${OVERWRITE_TRAIN}" != "1" ]; then
    echo "--- [TRAIN SKIP] ${MODEL_NAME} already exists -> ${HF_DIR} ---"
  else
    echo "--- [TRAIN] ${MODEL_NAME} ---"
    python warmup_debias/11_matched_distillation/train.py \
      --train-file "${TRAIN_DATA}" \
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

  echo "--- [SINGLE-MODEL BLACK-BOX 500x4] ${MODEL_NAME} ---"
  local BB_ARGS=()
  [ "${OVERWRITE_EVAL}" = "1" ] && BB_ARGS+=(--overwrite)
  python warmup_debias/11_matched_distillation/run_single_model_bb.py \
    --model-name "${MODEL_NAME}" \
    --model-path "${HF_DIR}" \
    --out-dir "${FOCUSED_DIR}/single_bb/${MODEL_NAME}" \
    --work-dir "${WORK_DIR}" \
    --seed "${SEED}" \
    --gpu-memory-utilization "${GPU_MEM_UTIL}" \
    --grad-batch-size "${GRAD_BS}" \
    "${BB_ARGS[@]}"
}

# 1. Zero-training stratified NLL & EOS diagnostic on existing 6 models
if has_stage "diag"; then
  echo "=== [TASK 1/4] Stratified Clean-Response NLL & EOS Calibration Diagnostic ==="
  python warmup_debias/11_matched_distillation/diag_stratified_nll.py \
    --eval-parquet "${CLEAN_EVAL_DATA}" \
    --train-parquet "${TRAIN_DATA}" \
    --batch-size 8 \
    --out-dir "${FOCUSED_DIR}"
fi

# 2. M1 w/o Stop Loss (--stop-weight 0)
if has_stage "no_stop"; then
  echo "=== [TASK 2/4] M1 w/o Stop Loss ==="
  run_train_and_eval \
    "wd_11_matched_b8_k1_sw0_s${SEED}" \
    "wd_11_matched_b8_k1_sw0" \
    --content-loss-mode matched \
    --stop-weight 0.0
fi

# 3. Pair-Weighted Masked SFT (--content-loss-mode pair_weighted_ce --stop-weight 1.0)
if has_stage "masked_sft"; then
  echo "=== [TASK 3/4] Pair-Weighted Masked SFT ==="
  run_train_and_eval \
    "wd_11_masked_pwce_b8_k1_s${SEED}" \
    "wd_11_masked_pwce_b8_k1" \
    --content-loss-mode pair_weighted_ce \
    --stop-weight 1.0
fi

# 4. M1 + Unmatched CE (--content-loss-mode matched --unmatched-ce-weight 1.0 --stop-weight 1.0)
if has_stage "unmatched_ce"; then
  echo "=== [TASK 4/4] M1 + Unmatched CE ==="
  run_train_and_eval \
    "wd_11_matched_unmce1_b8_k1_s${SEED}" \
    "wd_11_matched_unmce1_b8_k1" \
    --content-loss-mode matched \
    --unmatched-ce-weight 1.0 \
    --stop-weight 1.0
fi

# 5. Summary (+ optional single-model 500x4 black-box on existing references for apples-to-apples table)
if has_stage "summary"; then
  echo "=== [SUMMARY] Single-Model Black-Box Alignment & Unified Decision Tables ==="
  if [ "${ALSO_BB_EXISTING}" = "1" ]; then
    for SPEC in \
      "sft_u_clean_s42=checkpoints/unified_sft/sft_u_clean_s42/hf_model" \
      "sft_u_vanilla_s42=checkpoints/unified_sft/sft_u_vanilla_s42/hf_model" \
      "wd_11_matched_b8_k1_s42=checkpoints/warmup_debias_matched/wd_11_matched_b8_k1_s42/hf_model" \
      "wd_11_matched_b8_k1_pool128_s42=checkpoints/warmup_debias_matched/wd_11_matched_b8_k1_pool128_s42/hf_model" \
      "wd_11_matched_b16_k4_pool256_lr1.5e-6_s42=checkpoints/warmup_debias_matched/wd_11_matched_b16_k4_pool256_lr1.5e-6_s42/hf_model"; do
      MNAME="${SPEC%%=*}"
      MPATH="${SPEC#*=}"
      if [ -f "${MPATH}/config.json" ] && [ ! -f "${FOCUSED_DIR}/single_bb/${MNAME}/single_model_bb.json" ]; then
        echo "--- [SINGLE-MODEL BB EXISTING] ${MNAME} ---"
        python warmup_debias/11_matched_distillation/run_single_model_bb.py \
          --model-name "${MNAME}" \
          --model-path "${MPATH}" \
          --out-dir "${FOCUSED_DIR}/single_bb/${MNAME}" \
          --work-dir "${WORK_DIR}" \
          --seed "${SEED}" \
          --gpu-memory-utilization "${GPU_MEM_UTIL}" \
          --grad-batch-size "${GRAD_BS}"
      fi
    done
  fi

  python warmup_debias/11_matched_distillation/summarize_focused_plan.py \
    --out-dir "${FOCUSED_DIR}"
fi

echo "============================================================================"
echo "[Focused Plan] DONE $(date -Iseconds)"
echo "  1. Stratified NLL & EOS Report : ${FOCUSED_DIR}/STRATIFIED_NLL_REPORT.md"
echo "  2. Focused Decision Table      : ${FOCUSED_DIR}/FOCUSED_ABLATION_SUMMARY.md"
echo "============================================================================"
