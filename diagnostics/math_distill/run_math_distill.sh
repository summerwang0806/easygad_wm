#!/usr/bin/env bash
# ==============================================================================
# Math CoT Distillation Suite — Package 1 (GSM8K train -> Qwen2.5-0.5B)
# ==============================================================================
# Completely isolated from Dolly-15k and the 50-model suite.
# Built-in VRAM-wait + OOM-retry protection via diagnostics/utility_audit/gpu_guard.py.
#
# Stages (select subset via STAGES="..."):
#   1. prepare     : Pure-CPU download & format GSM8K train/test, SVAMP, optional MATH-500
#   2. gen_teacher : Generate 14B Clean & KGW (gamma=0.5, delta=3.0) math CoT parquets
#                    (needs ~34 GiB free VRAM on 40G/80G card for 14B vLLM)
#   3. train       : Train 3 x 0.5B students (Clean-SFT, Vanilla-SFT, Ours-Matched M1+M2)
#                    (needs ~12 GiB free VRAM, ~15-20 min each)
#   4. eval_math   : 5-shot GSM8K + SVAMP (+ optional MATH-500) on Base + 3 trained models
#                    Reporting standard single primary Accuracy (pass@1) per benchmark
#   5. eval_wm     : OW-Orig / OW-Train + Black-Box Full/Sander KGW radioactivity audit
#   6. summary     : Render MATH_DISTILL_SUMMARY.md
#
# Usage on server (~/EasyGAD):
#   # Step A (CPU, ~10s): prepare datasets
#   STAGES="prepare" bash diagnostics/math_distill/run_math_distill.sh 6
#
#   # Step B (quick Base 5-shot baseline check on GPU 6, ~3 min, ~8 GiB VRAM):
#   MODELS="base_qwen25_05b" STAGES="eval_math summary" bash diagnostics/math_distill/run_math_distill.sh 6
#
#   # Step C (full Package 1 pipeline; auto-waits if GPU VRAM is temporarily busy):
#   bash diagnostics/math_distill/run_math_distill.sh 2
# ==============================================================================
set -euo pipefail
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export VLLM_USE_V1=0

GPU_ID="${1:-${CUDA_VISIBLE_DEVICES:-0}}"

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

resolve_first_dir() {
  for d in "$@"; do
    if [ -n "${d}" ] && [ -d "${d}" ]; then
      echo "${d}"
      return 0
    fi
  done
  echo "${1:-}"
}

TEACHER_MODEL="${TEACHER_MODEL:-$(resolve_first_dir /app/public_models/Qwen2.5-14B-Instruct /shared/public_models/Qwen2.5-14B-Instruct)}"
STUDENT_MODEL="${STUDENT_MODEL:-$(resolve_first_dir /app/public_models/Qwen2.5-0.5B /shared/public_models/Qwen2.5-0.5B)}"

STAGES="${STAGES:-prepare gen_teacher train eval_math eval_wm summary}"
MODELS="${MODELS:-base_qwen25_05b math_clean_s42 math_vanilla_s42 math_matched_m2_s42}"

DATA_DIR="${DATA_DIR:-data/math_distill}"
CKPT_ROOT="${CKPT_ROOT:-checkpoints/math_distill/gsm8k_05b}"
OUT_DIR="${OUT_DIR:-diagnostics/results/math_distill/gsm8k_05b}"

GAMMA="${GAMMA:-0.5}"
DELTA="${DELTA:-3.0}"
HASH_KEY="${HASH_KEY:-15485863}"
SEED="${SEED:-42}"

# 7,473 train rows x 2 epochs: ~1,868 steps @ B=8 (matching Dolly 1-epoch step budget)
EPOCHS="${EPOCHS:-2}"
MICRO_BS="${MICRO_BS:-2}"
LR="${LR:-2e-6}"
MATCHED_LR="${MATCHED_LR:-3e-6}"

# Auto-adapt vLLM memory utilization & VRAM floor to 40G vs 80G GPU
GPU_TOTAL_MB="$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits -i "${GPU_ID%%,*}" 2>/dev/null | head -n1 | tr -d '[:space:]' || true)"
if [ -n "${GPU_TOTAL_MB}" ] && [ "${GPU_TOTAL_MB}" -ge 60000 ] 2>/dev/null; then
  GEN_GPU_UTIL="${GEN_GPU_UTIL:-0.48}"
  GEN_MIN_GB="${GEN_MIN_GB:-40}"
  EVAL_GPU_UTIL="${EVAL_GPU_UTIL:-0.20}"
  EVAL_MIN_GB="${EVAL_MIN_GB:-17}"
else
  GEN_GPU_UTIL="${GEN_GPU_UTIL:-0.88}"
  GEN_MIN_GB="${GEN_MIN_GB:-36}"
  EVAL_GPU_UTIL="${EVAL_GPU_UTIL:-0.35}"
  EVAL_MIN_GB="${EVAL_MIN_GB:-15}"
fi
GEN_BATCH_SIZE="${GEN_BATCH_SIZE:-16}"
PROMPT_MODE="${PROMPT_MODE:-completion}"
BENCHMARKS="${BENCHMARKS:-gsm8k svamp math500}"

OVERWRITE="${OVERWRITE:-0}"
OOM_MAX_RETRIES="${OOM_MAX_RETRIES:-60}"
OOM_WAIT_SEC="${OOM_WAIT_SEC:-90}"
VRAM_POLL_SEC="${VRAM_POLL_SEC:-60}"
DISABLE_VRAM_GUARD="${DISABLE_VRAM_GUARD:-0}"

mkdir -p "${DATA_DIR}" "${CKPT_ROOT}" "${OUT_DIR}"
LOG_FILE="${OUT_DIR}/run_math_distill.log"
exec > >(tee -a "${LOG_FILE}") 2>&1

echo "============================================================================"
echo "[Math Distill — Package 1 (GSM8K)] Started $(date -Iseconds) | GPU=${GPU_ID}"
echo "  STAGES=${STAGES}"
echo "  MODELS=${MODELS}"
echo "  TEACHER=${TEACHER_MODEL} | STUDENT=${STUDENT_MODEL}"
echo "  EPOCHS=${EPOCHS} | LR=${LR} | MATCHED_LR=${MATCHED_LR} | PROMPT_MODE=${PROMPT_MODE}"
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

run_gpu_guarded() {
  local min_gb="$1"
  shift 1
  local guard_flags=(
    --gpus "${GPU_ID}"
    --min-total-gb "${min_gb}"
    --max-retries "${OOM_MAX_RETRIES}"
    --wait-sec "${OOM_WAIT_SEC}"
    --poll-sec "${VRAM_POLL_SEC}"
  )
  if [ "${DISABLE_VRAM_GUARD}" = "1" ]; then
    guard_flags+=(--no-vram-wait)
  fi
  python diagnostics/utility_audit/gpu_guard.py "${guard_flags[@]}" -- "$@"
}

SRC_TRAIN="${DATA_DIR}/gsm8k_source_train.parquet"
SRC_TEST="${DATA_DIR}/gsm8k_source_test.parquet"
CLEAN_TRAIN="${DATA_DIR}/gsm8k_qwen2_5_14b_clean_train.parquet"
CLEAN_TEST="${DATA_DIR}/gsm8k_qwen2_5_14b_clean_test.parquet"
KGW_TRAIN="${DATA_DIR}/gsm8k_qwen2_5_14b_kgw_gamma${GAMMA}_delta${DELTA}_train.parquet"
KGW_TEST="${DATA_DIR}/gsm8k_qwen2_5_14b_kgw_gamma${GAMMA}_delta${DELTA}_test.parquet"

resolve_model_path() {
  local m="$1"
  case "${m}" in
    base_qwen25_05b) echo "${STUDENT_MODEL}" ;;
    *) echo "${CKPT_ROOT}/${m}/hf_model" ;;
  esac
}

# ------------------------------------------------------------------------------
# Stage 1: Prepare GSM8K / SVAMP / optional MATH-500 (Pure CPU)
# ------------------------------------------------------------------------------
if has_stage "prepare"; then
  echo "=== [Stage 1] Preparing Math Datasets (GSM8K, SVAMP, optional MATH-500) ==="
  python diagnostics/math_distill/prepare_math_data.py --out-dir "${DATA_DIR}"
fi

# ------------------------------------------------------------------------------
# Stage 2: 14B Teacher Clean & KGW CoT Generation
# ------------------------------------------------------------------------------
if has_stage "gen_teacher"; then
  echo "=== [Stage 2] Generating 14B Teacher Math CoT (Clean + KGW gamma=${GAMMA}, delta=${DELTA}) ==="
  gen_one() {
    local in_pq="$1"
    local out_pq="$2"
    local wm_mode="$3"
    if [ -f "${out_pq}" ] && [ "${OVERWRITE}" != "1" ]; then
      echo "--- [GEN SKIP] ${out_pq} exists ---"
      return 0
    fi
    echo "--- [GEN ${wm_mode}] ${out_pq} ---"
    run_gpu_guarded "${GEN_MIN_GB}" python wm_data/generate_teacher_data.py \
      --input "${in_pq}" \
      --output "${out_pq}" \
      --model "${TEACHER_MODEL}" \
      --watermark "${wm_mode}" \
      --context-width 1 \
      --gamma "${GAMMA}" \
      --delta "${DELTA}" \
      --hash-key "${HASH_KEY}" \
      --batch-size "${GEN_BATCH_SIZE}" \
      --shard-size 256 \
      --max-prompt-tokens 1024 \
      --max-new-tokens 1024 \
      --temperature 0.7 \
      --top-p 0.9 \
      --seed "${SEED}" \
      --gpu-memory-utilization "${GEN_GPU_UTIL}"
  }

  gen_one "${SRC_TEST}"  "${CLEAN_TEST}"  "none"
  gen_one "${SRC_TEST}"  "${KGW_TEST}"    "kgw"
  gen_one "${SRC_TRAIN}" "${CLEAN_TRAIN}" "none"
  gen_one "${SRC_TRAIN}" "${KGW_TRAIN}"   "kgw"
fi

# ------------------------------------------------------------------------------
# Stage 3: Train 0.5B Students (Clean-SFT, Vanilla-SFT, Ours-Matched M1+M2)
# ------------------------------------------------------------------------------
if has_stage "train"; then
  echo "=== [Stage 3] Training 0.5B Math Students ==="
  for m in ${MODELS}; do
    if [ "${m}" = "base_qwen25_05b" ]; then
      continue
    fi
    RUN_DIR="${CKPT_ROOT}/${m}"
    HF_DIR="${RUN_DIR}/hf_model"
    if [ -f "${HF_DIR}/config.json" ] && [ "${OVERWRITE}" != "1" ]; then
      echo "--- [TRAIN SKIP] ${m} ---"
      continue
    fi
    case "${m}" in
      math_clean_s42)
        echo "--- [TRAIN Clean-SFT] ${m} ---"
        run_gpu_guarded 12 python warmup_debias/01_vanilla_sft_ctrl/train.py \
          --model-path "${STUDENT_MODEL}" \
          --train-file "${CLEAN_TRAIN}" \
          --output-dir "${RUN_DIR}" \
          --epochs "${EPOCHS}" \
          --batch-size 8 \
          --micro-batch-size "${MICRO_BS}" \
          --lr "${LR}" \
          --weight-decay 0.01 \
          --grad-clip 0.2 \
          --warmup-ratio 0.03 \
          --lr-schedule constant \
          --seed "${SEED}"
        ;;
      math_vanilla_s42)
        echo "--- [TRAIN Vanilla-SFT (KGW)] ${m} ---"
        run_gpu_guarded 12 python warmup_debias/01_vanilla_sft_ctrl/train.py \
          --model-path "${STUDENT_MODEL}" \
          --train-file "${KGW_TRAIN}" \
          --output-dir "${RUN_DIR}" \
          --epochs "${EPOCHS}" \
          --batch-size 8 \
          --micro-batch-size "${MICRO_BS}" \
          --lr "${LR}" \
          --weight-decay 0.01 \
          --grad-clip 0.2 \
          --warmup-ratio 0.03 \
          --lr-schedule constant \
          --seed "${SEED}"
        ;;
      math_matched_m2_s42)
        echo "--- [TRAIN Ours-Matched (M1+M2, B=16, K=4, P=256)] ${m} ---"
        run_gpu_guarded 12 python warmup_debias/11_matched_distillation/train.py \
          --model-path "${STUDENT_MODEL}" \
          --train-file "${KGW_TRAIN}" \
          --output-dir "${RUN_DIR}" \
          --epochs "${EPOCHS}" \
          --batch-size 16 \
          --micro-batch-size "${MICRO_BS}" \
          --lr "${MATCHED_LR}" \
          --weight-decay 0.01 \
          --grad-clip 0.2 \
          --warmup-ratio 0.03 \
          --lr-schedule constant \
          --num-partners 4 \
          --match-pool-size 256 \
          --prefix-len 1 \
          --stop-weight 1.0 \
          --seed "${SEED}"
        ;;
      math_matched_m1_s42)
        echo "--- [TRAIN Ours-Matched (M1, B=8, K=1, P=0)] ${m} ---"
        run_gpu_guarded 12 python warmup_debias/11_matched_distillation/train.py \
          --model-path "${STUDENT_MODEL}" \
          --train-file "${KGW_TRAIN}" \
          --output-dir "${RUN_DIR}" \
          --epochs "${EPOCHS}" \
          --batch-size 8 \
          --micro-batch-size "${MICRO_BS}" \
          --lr "${LR}" \
          --weight-decay 0.01 \
          --grad-clip 0.2 \
          --warmup-ratio 0.03 \
          --lr-schedule constant \
          --num-partners 1 \
          --match-pool-size 0 \
          --prefix-len 1 \
          --stop-weight 1.0 \
          --seed "${SEED}"
        ;;
      *)
        echo "[WARN] Unknown training target: ${m}"
        ;;
    esac
  done
fi

# ------------------------------------------------------------------------------
# Stage 4: 5-Shot Math Reasoning Evaluation (GSM8K + SVAMP + optional MATH-500)
# ------------------------------------------------------------------------------
if has_stage "eval_math"; then
  echo "=== [Stage 4] 5-Shot Math Evaluation (${BENCHMARKS}, mode=${PROMPT_MODE}) ==="
  for m in ${MODELS}; do
    CKPT="$(resolve_model_path "${m}")"
    if [ ! -f "${CKPT}/config.json" ]; then
      echo "[WARN] Skipping missing checkpoint in eval_math: ${m} -> ${CKPT}"
      continue
    fi
    echo "--- [5-shot Math Eval] ${m} ---"
    # shellcheck disable=SC2086
    run_gpu_guarded "${EVAL_MIN_GB}" python diagnostics/math_distill/eval_math_5shot.py \
      --model-name "${m}" \
      --model-path "${CKPT}" \
      --data-dir "${DATA_DIR}" \
      --out-dir "${OUT_DIR}/eval_5shot" \
      --benchmarks ${BENCHMARKS} \
      --prompt-mode "${PROMPT_MODE}" \
      --gpu-memory-utilization "${EVAL_GPU_UTIL}"
  done
fi

# ------------------------------------------------------------------------------
# Stage 5: Watermark Radioactivity Audit (OW-Orig / OW-Train + BB Full / Sander)
# ------------------------------------------------------------------------------
if has_stage "eval_wm"; then
  echo "=== [Stage 5] Watermark Radioactivity Audit (KGW n=1, gamma=${GAMMA}, delta=${DELTA}) ==="
  for m in ${MODELS}; do
    CKPT="$(resolve_model_path "${m}")"
    if [ ! -f "${CKPT}/config.json" ]; then
      echo "[WARN] Skipping missing checkpoint in eval_wm: ${m} -> ${CKPT}"
      continue
    fi
    echo "--- [WM Audit] ${m} ---"
    run_gpu_guarded "${EVAL_MIN_GB}" python warmup_debias/11_matched_distillation/eval_ngram_radioactivity.py \
      --model-name "${m}" \
      --model-path "${CKPT}" \
      --teacher-model "${TEACHER_MODEL}" \
      --train-parquet "${KGW_TRAIN}" \
      --test-parquet "${KGW_TEST}" \
      --clean-eval-parquet "${CLEAN_TEST}" \
      --out-dir "${OUT_DIR}/wm_audit" \
      --context-width 1 \
      --gamma "${GAMMA}" \
      --delta "${DELTA}" \
      --hash-key "${HASH_KEY}" \
      --gpu-memory-utilization "${EVAL_GPU_UTIL}" \
      --skip-lmeval \
      --seed "${SEED}"
  done
fi

# ------------------------------------------------------------------------------
# Stage 6: Summary Table
# ------------------------------------------------------------------------------
if has_stage "summary"; then
  echo "=== [Stage 6] Rendering Math Distillation Summary ==="
  # shellcheck disable=SC2086
  python diagnostics/math_distill/summarize_math_distill.py \
    --out-dir "${OUT_DIR}" \
    --models ${MODELS}
fi

echo "============================================================================"
echo "[Math Distill] Finished $(date -Iseconds)"
echo "  Summary: ${OUT_DIR}/MATH_DISTILL_SUMMARY.md"
echo "============================================================================"
