#!/usr/bin/env bash
# Overnight 3-GPU Parallel Runner (GPU 0: 40GB, GPU 1: 80GB w/ 62GB free, GPU 2: 40GB)
# Runs all 7 Warmup SFT experiments on KGW delta=6, followed by:
#   - Dolly-500 KGW z-score/p-value + ROUGE-L + Seq-Rep-3
#   - Official WM-Basin 200-key x 100-window x 450-prompt black-box audit
#   - Final combined morning summary table: warmup_debias/OVERNIGHT_RESULTS.md
set -euo pipefail
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${REPO_DIR}"

if [ -f "/app/wwx/miniconda3/etc/profile.d/conda.sh" ]; then
  # shellcheck disable=SC1091
  source "/app/wwx/miniconda3/etc/profile.d/conda.sh"
  conda activate wm
fi

TRAIN_FILE="${TRAIN_FILE:-data/dolly15k_qwen2_5_14b_kgw_gamma0.5_delta3_newtrain.parquet}"
OUT_ROOT="${OUT_ROOT:-checkpoints/warmup_debias_delta3_fp32}"
mkdir -p "${OUT_ROOT}/logs"

eval_one() {
  local gpu_id="$1"
  local vllm_util="$2"
  local exp_name="$3"
  local hf_model="$4"
  local eval_dir="$5"

  if [ -f "${eval_dir}/eval_status.json" ] && grep -q '"wm_basin_rc": 0' "${eval_dir}/eval_status.json" && grep -q '"dolly_rc": 0' "${eval_dir}/eval_status.json"; then
    echo "[GPU ${gpu_id}] Skip eval (already done): ${exp_name}"
    return 0
  fi

  CUDA_VISIBLE_DEVICES="${gpu_id}" python warmup_debias/common/eval_runner.py \
    --exp-name "${exp_name}" \
    --hf-model "${hf_model}" \
    --eval-dir "${eval_dir}" \
    --gpu-memory-utilization "${vllm_util}" \
    --gamma 0.5 \
    --delta 3.0 \
    --skip-ppl
}

# ==============================================================================
# GPU 0 Queue (40GB free): 01_vanilla_sft_ctrl -> 02_prompt_blind_poe -> 03_local_lexical_sink
# ==============================================================================
run_gpu0() {
  local gpu=0
  local util=0.60

  # 1. Vanilla SFT Control
  local d1="${OUT_ROOT}/01_vanilla_sft_ctrl"
  if [ ! -f "${d1}/hf_model/config.json" ]; then
    echo "=== [GPU ${gpu}] Training 01_vanilla_sft_ctrl (fp32 master) ==="
    CUDA_VISIBLE_DEVICES=${gpu} python warmup_debias/01_vanilla_sft_ctrl/train.py \
      --train-file "${TRAIN_FILE}" --output-dir "${d1}"
  fi
  eval_one ${gpu} ${util} "wd_d3f_01_vanilla" "${d1}/hf_model" "${d1}/eval"

  # 2. Prompt-Blind PoE (Step 1: Uncond Bias -> Step 2: PoE Student)
  local d2_bias="${OUT_ROOT}/02_prompt_blind_poe/step1_uncond_bias"
  local d2_stu="${OUT_ROOT}/02_prompt_blind_poe/step2_poe_student"
  if [ ! -f "${d2_bias}/hf_model/config.json" ]; then
    echo "=== [GPU ${gpu}] Training 02_prompt_blind_poe (Step 1: Uncond Bias) ==="
    CUDA_VISIBLE_DEVICES=${gpu} python warmup_debias/02_prompt_blind_poe/train_uncond_bias.py \
      --train-file "${TRAIN_FILE}" --output-dir "${d2_bias}" --lr 5e-6
  fi
  if [ ! -f "${d2_stu}/hf_model/config.json" ]; then
    echo "=== [GPU ${gpu}] Training 02_prompt_blind_poe (Step 2: PoE Student) ==="
    CUDA_VISIBLE_DEVICES=${gpu} python warmup_debias/02_prompt_blind_poe/train_poe_student.py \
      --train-file "${TRAIN_FILE}" --bias-model-path "${d2_bias}/hf_model" \
      --output-dir "${d2_stu}" --poe-alpha 1.0
  fi
  eval_one ${gpu} ${util} "wd_d3f_02_poe_uncond" "${d2_stu}/hf_model" "${d2_stu}/eval"

  # 3. Local Lexical Sink (MemSinks-style temporary sink)
  local d3="${OUT_ROOT}/03_local_lexical_sink"
  if [ ! -f "${d3}/hf_model/config.json" ]; then
    echo "=== [GPU ${gpu}] Training 03_local_lexical_sink ==="
    CUDA_VISIBLE_DEVICES=${gpu} python warmup_debias/03_local_lexical_sink/train.py \
      --train-file "${TRAIN_FILE}" --output-dir "${d3}" --sink-dim 128 --sink-lr-mult 50.0
  fi
  eval_one ${gpu} ${util} "wd_d3f_03_lexical_sink" "${d3}/hf_model" "${d3}/eval"

  echo "=== [GPU ${gpu}] ALL QUEUED JOBS COMPLETE ==="
}

# ==============================================================================
# GPU 1 Queue (80GB, ~62GB free -> vLLM util 0.45): 04_cross_loss_sam -> 05_curvature_damped_adamw
# ==============================================================================
run_gpu1() {
  local gpu=1
  local util=0.45

  # 4. Cross-Loss SAM
  local d4="${OUT_ROOT}/04_cross_loss_sam"
  if [ ! -f "${d4}/hf_model/config.json" ]; then
    echo "=== [GPU ${gpu}] Training 04_cross_loss_sam ==="
    CUDA_VISIBLE_DEVICES=${gpu} python warmup_debias/04_cross_loss_sam/train.py \
      --train-file "${TRAIN_FILE}" --output-dir "${d4}" --rho 0.05
  fi
  eval_one ${gpu} ${util} "wd_d3f_04_cross_loss_sam" "${d4}/hf_model" "${d4}/eval"

  # 5. Explicit Fisher Curvature-Damped AdamW
  local d5="${OUT_ROOT}/05_curvature_damped_adamw"
  if [ ! -f "${d5}/hf_model/config.json" ]; then
    echo "=== [GPU ${gpu}] Training 05_curvature_damped_adamw ==="
    CUDA_VISIBLE_DEVICES=${gpu} python warmup_debias/05_curvature_damped_adamw/train.py \
      --train-file "${TRAIN_FILE}" --output-dir "${d5}" --damp-beta 2.0
  fi
  eval_one ${gpu} ${util} "wd_d3f_05_curv_adamw" "${d5}/hf_model" "${d5}/eval"

  echo "=== [GPU ${gpu}] ALL QUEUED JOBS COMPLETE ==="
}

# ==============================================================================
# GPU 2 Queue (40GB free): 06_output_head_sam -> 07_entropy_kl_anchor
# ==============================================================================
run_gpu2() {
  local gpu=2
  local util=0.60

  # 6. Output-Head / Late-Layer SAM
  local d6="${OUT_ROOT}/06_output_head_sam"
  if [ ! -f "${d6}/hf_model/config.json" ]; then
    echo "=== [GPU ${gpu}] Training 06_output_head_sam ==="
    CUDA_VISIBLE_DEVICES=${gpu} python warmup_debias/06_output_head_sam/train.py \
      --train-file "${TRAIN_FILE}" --output-dir "${d6}" --rho 0.10 --last-k-layers 3
  fi
  eval_one ${gpu} ${util} "wd_d3f_06_head_sam" "${d6}/hf_model" "${d6}/eval"

  # 7. Entropy-Adaptive KL Anchor
  local d7="${OUT_ROOT}/07_entropy_kl_anchor"
  if [ ! -f "${d7}/hf_model/config.json" ]; then
    echo "=== [GPU ${gpu}] Training 07_entropy_kl_anchor ==="
    CUDA_VISIBLE_DEVICES=${gpu} python warmup_debias/07_entropy_kl_anchor/train.py \
      --train-file "${TRAIN_FILE}" --output-dir "${d7}" --entropy-tau 2.0 --kl-max-weight 0.5
  fi
  eval_one ${gpu} ${util} "wd_d3f_07_entropy_kl" "${d7}/hf_model" "${d7}/eval"

  echo "=== [GPU ${gpu}] ALL QUEUED JOBS COMPLETE ==="
}

echo "=== Launching 3-GPU Overnight Warmup Debiasing Suite ==="
echo "Logs: ${OUT_ROOT}/logs/gpu{0,1,2}.log"

run_gpu0 > "${OUT_ROOT}/logs/gpu0.log" 2>&1 &
PID0=$!
run_gpu1 > "${OUT_ROOT}/logs/gpu1.log" 2>&1 &
PID1=$!
run_gpu2 > "${OUT_ROOT}/logs/gpu2.log" 2>&1 &
PID2=$!

echo "PIDs: GPU0=${PID0}, GPU1=${PID1}, GPU2=${PID2}"
wait "${PID0}" "${PID1}" "${PID2}"

echo "=== All 3 GPU queues finished! Running wm_basin summary & combined report ==="
python wm_basin/07_summarize_results.py --work-dir wm_basin_work || true
python warmup_debias/scripts/summarize_all.py \
  --runs-dir "${OUT_ROOT}" \
  --output-md warmup_debias/OVERNIGHT_RESULTS.md

echo "=== OVERNIGHT SUITE COMPLETE! See warmup_debias/OVERNIGHT_RESULTS.md ==="
