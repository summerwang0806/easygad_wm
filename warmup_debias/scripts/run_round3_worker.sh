#!/usr/bin/env bash
# Worker executed inside each independent tmux session (wm_r3_gpu0 / wm_r3_gpu2 / wm_r3_gpu1).
# Runs hyperparameter-free Route 1 (09_auto_curv_adamw) vs Route 2 (10_auto_dual_space)
# using vanilla SFT default lr=1e-6 (0 new tuned hyperparameters!), then evaluates
# Dolly quality + WM-Basin 100x450 and updates warmup_debias/MASTER_RESULTS.md.
set -euo pipefail
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

ROLE="${1:?Usage: run_round3_worker.sh [route1_core|route2_all|route1_sqrt] [gpu_id]}"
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
OUT_ROOT="checkpoints/warmup_debias_round3"
R1_BIAS_MODEL="checkpoints/warmup_debias_delta3_fp32/02_prompt_blind_poe/step1_uncond_bias/hf_model"
mkdir -p "${OUT_ROOT}"

PPL_FLAG=""
if [ ! -d "/shared/public_models/Llama-3-8B" ]; then
  PPL_FLAG="--skip-ppl"
fi

eval_and_update() {
  local gpu_id="$1"
  local vllm_util="$2"
  local exp_name="$3"
  local hf_model="$4"
  local eval_dir="$5"

  if [ -f "${eval_dir}/eval_status.json" ] && grep -q '"wm_basin_rc": 0' "${eval_dir}/eval_status.json" && grep -q '"dolly_rc": 0' "${eval_dir}/eval_status.json"; then
    echo "[GPU ${gpu_id}] Skip eval (already done): ${exp_name}"
  else
    CUDA_VISIBLE_DEVICES="${gpu_id}" python warmup_debias/common/eval_runner.py \
      --exp-name "${exp_name}" \
      --hf-model "${hf_model}" \
      --eval-dir "${eval_dir}" \
      --gpu-memory-utilization "${vllm_util}" \
      --gamma 0.5 \
      --delta 3.0 \
      ${PPL_FLAG}
  fi

  echo "=== [GPU ${gpu_id}] Updating MASTER_RESULTS.md after ${exp_name} ==="
  python wm_basin/07_summarize_results.py --work-dir wm_basin_work || true
  python warmup_debias/scripts/summarize_all.py || true
}

if [ "${ROLE}" = "route1_core" ]; then
  UTIL="${VLLM_UTIL:-0.65}"

  # 1. Route 1 Base: Auto-Wiener-Curv (0 new hyperparams, vanilla lr=1e-6)
  D1="${OUT_ROOT}/auto_wiener_curv"
  if [ ! -f "${D1}/hf_model/config.json" ]; then
    echo "=== [GPU ${GPU}] Training wd_r3_auto_wiener_curv ==="
    CUDA_VISIBLE_DEVICES=${GPU} python warmup_debias/09_auto_curv_adamw/train.py \
      --train-file "${TRAIN_FILE}" --output-dir "${D1}" --curv-mode wiener --lr 1e-6
  fi
  eval_and_update ${GPU} ${UTIL} "wd_r3_auto_wiener_curv" "${D1}/hf_model" "${D1}/eval"

  # 2. Route 1 Full: Auto-Proj-Curv (1st-order ortho proj + 2nd-order Wiener curv, 0 new hyperparams)
  D2="${OUT_ROOT}/auto_proj_curv"
  if [ ! -f "${D2}/hf_model/config.json" ]; then
    echo "=== [GPU ${GPU}] Training wd_r3_auto_proj_curv ==="
    CUDA_VISIBLE_DEVICES=${GPU} python warmup_debias/09_auto_curv_adamw/train.py \
      --train-file "${TRAIN_FILE}" --output-dir "${D2}" --curv-mode wiener --ortho-proj --lr 1e-6
  fi
  eval_and_update ${GPU} ${UTIL} "wd_r3_auto_proj_curv" "${D2}/hf_model" "${D2}/eval"

  echo "=== [GPU ${GPU}] ROUND 3 ROUTE 1 CORE QUEUE COMPLETE! ==="

elif [ "${ROLE}" = "route2_all" ]; then
  UTIL="${VLLM_UTIL:-0.65}"

  # 1. Route 2a: Uncertainty-Adaptive PoE + Auto-Wiener-Curv (0 new hyperparams, vanilla lr=1e-6)
  D1="${OUT_ROOT}/dual_adaptive_poe"
  if [ ! -f "${D1}/hf_model/config.json" ]; then
    echo "=== [GPU ${GPU}] Training wd_r3_dual_adaptive_poe ==="
    CUDA_VISIBLE_DEVICES=${GPU} python warmup_debias/10_auto_dual_space/train.py \
      --train-file "${TRAIN_FILE}" --bias-model-path "${R1_BIAS_MODEL}" \
      --output-dir "${D1}" --dist-mode adaptive_poe --curv-mode wiener --lr 1e-6
  fi
  eval_and_update ${GPU} ${UTIL} "wd_r3_dual_adaptive_poe" "${D1}/hf_model" "${D1}/eval"

  # 2. Route 2b: Utama Confidence Reg + Auto-Wiener-Curv (0 new hyperparams, vanilla lr=1e-6)
  D2="${OUT_ROOT}/dual_conf_reg"
  if [ ! -f "${D2}/hf_model/config.json" ]; then
    echo "=== [GPU ${GPU}] Training wd_r3_dual_conf_reg ==="
    CUDA_VISIBLE_DEVICES=${GPU} python warmup_debias/10_auto_dual_space/train.py \
      --train-file "${TRAIN_FILE}" --bias-model-path "${R1_BIAS_MODEL}" \
      --output-dir "${D2}" --dist-mode conf_reg --curv-mode wiener --lr 1e-6
  fi
  eval_and_update ${GPU} ${UTIL} "wd_r3_dual_conf_reg" "${D2}/hf_model" "${D2}/eval"

  echo "=== [GPU ${GPU}] ROUND 3 ROUTE 2 ALL QUEUE COMPLETE! ==="

elif [ "${ROLE}" = "route1_sqrt" ]; then
  # GPU 1 (80GB card with ~42GB free) -> keep vLLM util conservative at 0.28
  UTIL="${VLLM_UTIL:-0.28}"

  # Route 1 Variant: Auto-Sqrt-Curv (0 new hyperparams, vanilla lr=1e-6)
  D1="${OUT_ROOT}/auto_sqrt_curv"
  if [ ! -f "${D1}/hf_model/config.json" ]; then
    echo "=== [GPU ${GPU}] Training wd_r3_auto_sqrt_curv ==="
    CUDA_VISIBLE_DEVICES=${GPU} python warmup_debias/09_auto_curv_adamw/train.py \
      --train-file "${TRAIN_FILE}" --output-dir "${D1}" --curv-mode sqrt --lr 1e-6
  fi
  eval_and_update ${GPU} ${UTIL} "wd_r3_auto_sqrt_curv" "${D1}/hf_model" "${D1}/eval"

  echo "=== [GPU ${GPU}] ROUND 3 ROUTE 1 SQRT QUEUE COMPLETE! ==="

else
  echo "Unknown role: ${ROLE} (expected route1_core, route2_all, or route1_sqrt)" >&2
  exit 1
fi
