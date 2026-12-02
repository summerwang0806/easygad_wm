#!/usr/bin/env bash
# Module 3 (Curvature Damping) Diagnostic & Controlled Verification Runner.
# Usage:
#   bash warmup_debias/scripts/run_module3_check.sh diag [gpu_id]
#   bash warmup_debias/scripts/run_module3_check.sh ctrl_low_lr [gpu_id]
#   bash warmup_debias/scripts/run_module3_check.sh exp4_shift [gpu_id]
#   bash warmup_debias/scripts/run_module3_check.sh exp4_wce [gpu_id]
set -euo pipefail
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

MODE="${1:?Usage: run_module3_check.sh [diag|ctrl_low_lr|exp4_shift|exp4_wce] [gpu_id]}"
GPU="${2:-0}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${REPO_DIR}"

if [ -f "/app/wwx/miniconda3/etc/profile.d/conda.sh" ]; then
  # shellcheck disable=SC1091
  source "/app/wwx/miniconda3/etc/profile.d/conda.sh"
  conda activate wm
fi

TRAIN_FILE="data/dolly15k_qwen2_5_14b_kgw_gamma0.5_delta3_newtrain.parquet"
OUT_ROOT="checkpoints/warmup_debias_module3"
R1_BIAS_MODEL="checkpoints/warmup_debias_delta3_fp32/02_prompt_blind_poe/step1_uncond_bias/hf_model"
mkdir -p "${OUT_ROOT}"

PPL_FLAG=""
if [ ! -d "/shared/public_models/Llama-3-8B" ]; then
  PPL_FLAG="--skip-ppl"
fi
UTIL="${VLLM_UTIL:-0.55}"

eval_and_update() {
  local exp_name="$1"
  local hf_model="$2"
  local eval_dir="$3"

  if [ -f "${eval_dir}/eval_status.json" ] && grep -q '"wm_basin_rc": 0' "${eval_dir}/eval_status.json" && grep -q '"dolly_rc": 0' "${eval_dir}/eval_status.json"; then
    echo "[GPU ${GPU}] Skip eval (already done): ${exp_name}"
  else
    CUDA_VISIBLE_DEVICES="${GPU}" python warmup_debias/common/eval_runner.py \
      --exp-name "${exp_name}" \
      --hf-model "${hf_model}" \
      --eval-dir "${eval_dir}" \
      --gpu-memory-utilization "${UTIL}" \
      --gamma 0.5 \
      --delta 3.0 \
      ${PPL_FLAG}
  fi

  python wm_basin/07_summarize_results.py --work-dir wm_basin_work || true
  python warmup_debias/scripts/summarize_all.py || true
}

if [ "${MODE}" = "diag" ]; then
  echo "=== [GPU ${GPU}] Running Module 3 Zero-Training Diagnostic (~3 min) ==="
  CUDA_VISIBLE_DEVICES="${GPU}" python warmup_debias/00_diag_curvature/diag_curv_module3.py \
    --train-file "${TRAIN_FILE}" \
    --bias-model-path "${R1_BIAS_MODEL}"

elif [ "${MODE}" = "ctrl_low_lr" ]; then
  # Control 2: Low-LR Vanilla SFT to check whether R1/R2 05_curv_adamw was hidden LR shrinkage
  for spec in "vanilla_lr15e7:1.5e-7" "vanilla_lr3e7:3e-7"; do
    NAME="${spec%%:*}"
    LR="${spec##*:}"
    D="${OUT_ROOT}/${NAME}"
    if [ ! -f "${D}/hf_model/config.json" ]; then
      echo "=== [GPU ${GPU}] Training wd_m3_${NAME} (lr=${LR}) ==="
      CUDA_VISIBLE_DEVICES="${GPU}" python warmup_debias/01_vanilla_sft_ctrl/train.py \
        --train-file "${TRAIN_FILE}" --output-dir "${D}" --lr "${LR}"
    fi
    eval_and_update "wd_m3_${NAME}" "${D}/hf_model" "${D}/eval"
  done

elif [ "${MODE}" = "exp4_shift" ]; then
  # Exp 4a & 4b with purified wm_logit_shift curvature proxy (only run if diag passes!)
  D1="${OUT_ROOT}/pure_wm_curv_shift"
  if [ ! -f "${D1}/hf_model/config.json" ]; then
    echo "=== [GPU ${GPU}] Training wd_m3_pure_wm_curv_shift ==="
    CUDA_VISIBLE_DEVICES="${GPU}" python warmup_debias/10_auto_dual_space/train.py \
      --train-file "${TRAIN_FILE}" --bias-model-path "${R1_BIAS_MODEL}" \
      --output-dir "${D1}" --dist-mode vanilla --curv-mode wiener --curv-proxy wm_logit_shift --lr 1e-6
  fi
  eval_and_update "wd_m3_pure_wm_curv_shift" "${D1}/hf_model" "${D1}/eval"

  D2="${OUT_ROOT}/confreg_wm_curv_shift"
  if [ ! -f "${D2}/hf_model/config.json" ]; then
    echo "=== [GPU ${GPU}] Training wd_m3_confreg_wm_curv_shift ==="
    CUDA_VISIBLE_DEVICES="${GPU}" python warmup_debias/10_auto_dual_space/train.py \
      --train-file "${TRAIN_FILE}" --bias-model-path "${R1_BIAS_MODEL}" \
      --output-dir "${D2}" --dist-mode conf_reg --curv-mode wiener --curv-proxy wm_logit_shift --lr 1e-6
  fi
  eval_and_update "wd_m3_confreg_wm_curv_shift" "${D2}/hf_model" "${D2}/eval"

elif [ "${MODE}" = "exp4_wce" ]; then
  # Exp 4a & 4b with purified wm_weighted_ce curvature proxy (only run if diag passes!)
  D1="${OUT_ROOT}/pure_wm_curv_wce"
  if [ ! -f "${D1}/hf_model/config.json" ]; then
    echo "=== [GPU ${GPU}] Training wd_m3_pure_wm_curv_wce ==="
    CUDA_VISIBLE_DEVICES="${GPU}" python warmup_debias/10_auto_dual_space/train.py \
      --train-file "${TRAIN_FILE}" --bias-model-path "${R1_BIAS_MODEL}" \
      --output-dir "${D1}" --dist-mode vanilla --curv-mode wiener --curv-proxy wm_weighted_ce --lr 1e-6
  fi
  eval_and_update "wd_m3_pure_wm_curv_wce" "${D1}/hf_model" "${D1}/eval"

  D2="${OUT_ROOT}/confreg_wm_curv_wce"
  if [ ! -f "${D2}/hf_model/config.json" ]; then
    echo "=== [GPU ${GPU}] Training wd_m3_confreg_wm_curv_wce ==="
    CUDA_VISIBLE_DEVICES="${GPU}" python warmup_debias/10_auto_dual_space/train.py \
      --train-file "${TRAIN_FILE}" --bias-model-path "${R1_BIAS_MODEL}" \
      --output-dir "${D2}" --dist-mode conf_reg --curv-mode wiener --curv-proxy wm_weighted_ce --lr 1e-6
  fi
  eval_and_update "wd_m3_confreg_wm_curv_wce" "${D2}/hf_model" "${D2}/eval"

else
  echo "Unknown mode: ${MODE} (expected diag, ctrl_low_lr, exp4_shift, or exp4_wce)" >&2
  exit 1
fi
