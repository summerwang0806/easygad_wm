#!/usr/bin/env bash
# Worker executed inside each independent tmux session (wm_r2_gpu2 / wm_r2_gpu1).
# Runs training -> Dolly eval (with Llama-3-8B PPL if available) -> WM-Basin 100x450
# -> immediately updates warmup_debias/MASTER_RESULTS.md after EVERY model!
set -euo pipefail
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

ROLE="${1:?Usage: run_round2_worker.sh [gpu2|gpu1]}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${REPO_DIR}"

if [ -f "/app/wwx/miniconda3/etc/profile.d/conda.sh" ]; then
  # shellcheck disable=SC1091
  source "/app/wwx/miniconda3/etc/profile.d/conda.sh"
  conda activate wm
fi

TRAIN_FILE="data/dolly15k_qwen2_5_14b_kgw_gamma0.5_delta3_newtrain.parquet"
OUT_ROOT="checkpoints/warmup_debias_round2"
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

if [ "${ROLE}" = "gpu2" ]; then
  GPU=2
  UTIL=0.60

  # 1. Curv-AdamW (beta=2.0, lr=3e-6) — LR compensation for task effective step size
  D1="${OUT_ROOT}/curv_b2_lr3e6"
  if [ ! -f "${D1}/hf_model/config.json" ]; then
    echo "=== [GPU ${GPU}] Training wd_r2_curv_b2_lr3e6 ==="
    CUDA_VISIBLE_DEVICES=${GPU} python warmup_debias/05_curvature_damped_adamw/train.py \
      --train-file "${TRAIN_FILE}" --output-dir "${D1}" --damp-beta 2.0 --lr 3e-6
  fi
  eval_and_update ${GPU} ${UTIL} "wd_r2_curv_b2_lr3e6" "${D1}/hf_model" "${D1}/eval"

  # 2. Curv-AdamW (beta=1.0, lr=2e-6) — lighter damping Pareto point
  D2="${OUT_ROOT}/curv_b1_lr2e6"
  if [ ! -f "${D2}/hf_model/config.json" ]; then
    echo "=== [GPU ${GPU}] Training wd_r2_curv_b1_lr2e6 ==="
    CUDA_VISIBLE_DEVICES=${GPU} python warmup_debias/05_curvature_damped_adamw/train.py \
      --train-file "${TRAIN_FILE}" --output-dir "${D2}" --damp-beta 1.0 --lr 2e-6
  fi
  eval_and_update ${GPU} ${UTIL} "wd_r2_curv_b1_lr2e6" "${D2}/hf_model" "${D2}/eval"

  # 3. Ultimate Combo: PoE (alpha=0.3) + Curv-AdamW (beta=1.5, lr=2.5e-6)
  D3="${OUT_ROOT}/poe03_curv_b15_lr25e6"
  if [ ! -f "${D3}/hf_model/config.json" ]; then
    echo "=== [GPU ${GPU}] Training wd_r2_poe03_curv_b15_lr25e6 ==="
    CUDA_VISIBLE_DEVICES=${GPU} python warmup_debias/08_poe_plus_curv_adamw/train.py \
      --train-file "${TRAIN_FILE}" --bias-model-path "${R1_BIAS_MODEL}" \
      --output-dir "${D3}" --poe-alpha 0.3 --damp-beta 1.5 --lr 2.5e-6
  fi
  eval_and_update ${GPU} ${UTIL} "wd_r2_poe03_curv_b15_lr25e6" "${D3}/hf_model" "${D3}/eval"

  echo "=== [GPU ${GPU}] ROUND 2 QUEUE COMPLETE! ==="

elif [ "${ROLE}" = "gpu1" ]; then
  GPU=1
  UTIL=0.28

  # 1. Prompt-Blind PoE (alpha=0.4, reusing R1 step1 bias model)
  D1="${OUT_ROOT}/poe_a04"
  if [ ! -f "${D1}/hf_model/config.json" ]; then
    echo "=== [GPU ${GPU}] Training wd_r2_poe_a04 ==="
    CUDA_VISIBLE_DEVICES=${GPU} python warmup_debias/02_prompt_blind_poe/train_poe_student.py \
      --train-file "${TRAIN_FILE}" --bias-model-path "${R1_BIAS_MODEL}" \
      --output-dir "${D1}" --poe-alpha 0.4
  fi
  eval_and_update ${GPU} ${UTIL} "wd_r2_poe_a04" "${D1}/hf_model" "${D1}/eval"

  # 2. Prompt-Blind PoE with gentler Step 1 (bias lr=1e-6) + Step 2 (alpha=0.7)
  D2_BIAS="${OUT_ROOT}/poe_blr1e6_a07/step1_bias"
  D2_STU="${OUT_ROOT}/poe_blr1e6_a07/step2_student"
  if [ ! -f "${D2_BIAS}/hf_model/config.json" ]; then
    echo "=== [GPU ${GPU}] Training wd_r2_poe_blr1e6_a07 (Step 1 bias lr=1e-6) ==="
    CUDA_VISIBLE_DEVICES=${GPU} python warmup_debias/02_prompt_blind_poe/train_uncond_bias.py \
      --train-file "${TRAIN_FILE}" --output-dir "${D2_BIAS}" --lr 1e-6
  fi
  if [ ! -f "${D2_STU}/hf_model/config.json" ]; then
    echo "=== [GPU ${GPU}] Training wd_r2_poe_blr1e6_a07 (Step 2 alpha=0.7) ==="
    CUDA_VISIBLE_DEVICES=${GPU} python warmup_debias/02_prompt_blind_poe/train_poe_student.py \
      --train-file "${TRAIN_FILE}" --bias-model-path "${D2_BIAS}/hf_model" \
      --output-dir "${D2_STU}" --poe-alpha 0.7
  fi
  eval_and_update ${GPU} ${UTIL} "wd_r2_poe_blr1e6_a07" "${D2_STU}/hf_model" "${D2_STU}/eval"

  echo "=== [GPU ${GPU}] ROUND 2 QUEUE COMPLETE! ==="
else
  echo "Unknown role: ${ROLE} (expected gpu2 or gpu1)" >&2
  exit 1
fi
