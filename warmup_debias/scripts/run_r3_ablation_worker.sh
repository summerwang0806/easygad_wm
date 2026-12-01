#!/usr/bin/env bash
# Worker for ConfReg 3-way ablation (all 0 new hyperparameters, vanilla lr=1e-6, standard AdamW).
set -euo pipefail
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

ROLE="${1:?Usage: run_r3_ablation_worker.sh [pure_conf_reg|no_bias_gate|no_u_gate] [gpu_id]}"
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
OUT_ROOT="checkpoints/warmup_debias_round3_ablation"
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

  echo "=== [GPU ${GPU}] Updating MASTER_RESULTS.md after ${exp_name} ==="
  python wm_basin/07_summarize_results.py --work-dir wm_basin_work || true
  python warmup_debias/scripts/summarize_all.py || true
}

if [ "${ROLE}" = "pure_conf_reg" ]; then
  # Ablation 1: Pure ConfReg + Vanilla AdamW (removes downstream Wiener curvature)
  D="${OUT_ROOT}/pure_conf_reg"
  if [ ! -f "${D}/hf_model/config.json" ]; then
    echo "=== [GPU ${GPU}] Training wd_r3_abl_pure_conf_reg ==="
    CUDA_VISIBLE_DEVICES=${GPU} python warmup_debias/10_auto_dual_space/train.py \
      --train-file "${TRAIN_FILE}" --bias-model-path "${R1_BIAS_MODEL}" \
      --output-dir "${D}" --dist-mode conf_reg --curv-mode none --lr 1e-6
  fi
  eval_and_update "wd_r3_abl_pure_conf_reg" "${D}/hf_model" "${D}/eval"

elif [ "${ROLE}" = "no_bias_gate" ]; then
  # Ablation 2: Removes prompt-blind bias gate I[Delta_uncond > 0] (w_soft = u_t only, no bias model!)
  D="${OUT_ROOT}/no_bias_gate"
  if [ ! -f "${D}/hf_model/config.json" ]; then
    echo "=== [GPU ${GPU}] Training wd_r3_abl_no_bias_gate ==="
    CUDA_VISIBLE_DEVICES=${GPU} python warmup_debias/10_auto_dual_space/train.py \
      --train-file "${TRAIN_FILE}" \
      --output-dir "${D}" --dist-mode conf_reg --curv-mode none --no-bias-gate --lr 1e-6
  fi
  eval_and_update "wd_r3_abl_no_bias_gate" "${D}/hf_model" "${D}/eval"

elif [ "${ROLE}" = "no_u_gate" ]; then
  # Ablation 3: Removes clean-base uncertainty gate u_t (hard w_soft = I[Delta_uncond > 0])
  D="${OUT_ROOT}/no_u_gate"
  if [ ! -f "${D}/hf_model/config.json" ]; then
    echo "=== [GPU ${GPU}] Training wd_r3_abl_no_u_gate ==="
    CUDA_VISIBLE_DEVICES=${GPU} python warmup_debias/10_auto_dual_space/train.py \
      --train-file "${TRAIN_FILE}" --bias-model-path "${R1_BIAS_MODEL}" \
      --output-dir "${D}" --dist-mode conf_reg --curv-mode none --no-u-gate --lr 1e-6
  fi
  eval_and_update "wd_r3_abl_no_u_gate" "${D}/hf_model" "${D}/eval"

else
  echo "Unknown role: ${ROLE} (expected pure_conf_reg, no_bias_gate, or no_u_gate)" >&2
  exit 1
fi

echo "=== [GPU ${GPU}] ABLATION ${ROLE} COMPLETE! ==="
