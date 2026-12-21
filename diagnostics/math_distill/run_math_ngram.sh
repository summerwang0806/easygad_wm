#!/usr/bin/env bash
# ==============================================================================
# Math CoT Higher-Order n-Gram (n=2, 3) Generalization Probe (GSM8K -> 0.5B)
# ==============================================================================
# Reuses existing Base, Clean-SFT, and GSM8K source parquets.
# Built-in VRAM-wait + OOM-retry protection via diagnostics/utility_audit/gpu_guard.py.
#
# Stages (select subset via STAGES="..."):
#   1. cov     : Pure-CPU (~30s) offline coverage replay for n=1,2,3 on Math CoT
#   2. gen_n2  : Generate 14B KGW n=2 (concat, gamma=0.5, delta=3.0) train & test
#   3. run_n2  : Train Watermark-SFT (n=2) + Ours-Matched (p=2+M2, B=16, P=1024, lr=1e-6),
#                run 5-shot Chat & Completion eval + n=2 WM audit (+ Base & Clean-SFT WM audit)
#   4. gen_n3  : Generate 14B KGW n=3 (concat, gamma=0.5, delta=3.0) train & test
#   5. run_n3  : Train Watermark-SFT (n=3) + Ours-Matched (p=3+M2, B=16, P=2048, lr=1e-6),
#                run 5-shot Chat & Completion eval + n=3 WM audit (+ Base & Clean-SFT WM audit)
#   6. summary : Render MATH_NGRAM_SUMMARY.md across n=1, 2, 3
#
# Usage on server (~/EasyGAD):
#   # Quick 30s CPU coverage check first:
#   STAGES="cov" bash diagnostics/math_distill/run_math_ngram.sh 0
#
#   # Run full n=2 & n=3 pipeline (auto-waits if GPU busy):
#   bash diagnostics/math_distill/run_math_ngram.sh 2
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

STAGES="${STAGES:-cov gen_n2 run_n2 gen_n3 run_n3 summary}"
DATA_DIR="${DATA_DIR:-data/math_distill}"
CKPT_ROOT="${CKPT_ROOT:-checkpoints/math_distill/gsm8k_05b}"
OUT_DIR="${OUT_DIR:-diagnostics/results/math_distill/gsm8k_05b}"

SEEDING_SCHEME="${SEEDING_SCHEME:-concat}"
GAMMA="${GAMMA:-0.5}"
DELTA="${DELTA:-3.0}"
HASH_KEY="${HASH_KEY:-15485863}"
SEED="${SEED:-42}"

EPOCHS="${EPOCHS:-2}"
MICRO_BS="${MICRO_BS:-2}"
VANILLA_LR="${VANILLA_LR:-2e-6}"
MATCHED_LR="${MATCHED_LR:-1e-6}"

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
GEN_BATCH_SIZE="${GEN_BATCH_SIZE:-64}"

OVERWRITE="${OVERWRITE:-0}"
OOM_MAX_RETRIES="${OOM_MAX_RETRIES:-60}"
OOM_WAIT_SEC="${OOM_WAIT_SEC:-90}"
VRAM_POLL_SEC="${VRAM_POLL_SEC:-60}"
DISABLE_VRAM_GUARD="${DISABLE_VRAM_GUARD:-0}"

mkdir -p "${DATA_DIR}" "${CKPT_ROOT}" "${OUT_DIR}/ngram"
LOG_FILE="${OUT_DIR}/ngram/run_math_ngram.log"
exec > >(tee -a "${LOG_FILE}") 2>&1

echo "============================================================================"
echo "[Math CoT n-gram Probe (n=2,3)] Started $(date -Iseconds) | GPU=${GPU_ID}"
echo "  STAGES=${STAGES}"
echo "  GEN_BATCH_SIZE=${GEN_BATCH_SIZE} | GEN_GPU_UTIL=${GEN_GPU_UTIL} (min ${GEN_MIN_GB}G)"
echo "  EPOCHS=${EPOCHS} | VANILLA_LR=${VANILLA_LR} | MATCHED_LR=${MATCHED_LR}"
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
CLEAN_TEST="${DATA_DIR}/gsm8k_qwen2_5_14b_clean_test.parquet"
N1_TRAIN="${DATA_DIR}/gsm8k_qwen2_5_14b_kgw_gamma${GAMMA}_delta${DELTA}_train.parquet"

ngram_train_pq() { echo "${DATA_DIR}/gsm8k_qwen2_5_14b_kgw_${SEEDING_SCHEME}_n${1}_gamma${GAMMA}_delta${DELTA}_train.parquet"; }
ngram_test_pq()  { echo "${DATA_DIR}/gsm8k_qwen2_5_14b_kgw_${SEEDING_SCHEME}_n${1}_gamma${GAMMA}_delta${DELTA}_test.parquet"; }

# ------------------------------------------------------------------------------
# Stage 1: Pure-CPU Math CoT n=1,2,3 Coverage Replay (~30s)
# ------------------------------------------------------------------------------
if has_stage "cov"; then
  echo "=== [Stage 1] Pure-CPU Math CoT Coverage Replay (n=1, 2, 3) ==="
  COV_DIR="${OUT_DIR}/ngram/coverage"
  mkdir -p "${COV_DIR}"
  python warmup_debias/11_matched_distillation/diag_ngram_coverage.py \
    --train-file "${N1_TRAIN}" \
    --tokenizer "${STUDENT_MODEL}" \
    --prefix-lens 1 2 3 \
    --seed "${SEED}" \
    --out-dir "${COV_DIR}"
  cat "${COV_DIR}/NGRAM_COVERAGE_REPORT.md"
fi

gen_math_ngram() {
  local N="$1"
  local OUT_TEST
  local OUT_TRAIN
  OUT_TEST="$(ngram_test_pq "${N}")"
  OUT_TRAIN="$(ngram_train_pq "${N}")"

  if [ -f "${OUT_TEST}" ] && [ "${OVERWRITE}" != "1" ]; then
    echo "--- [GEN SKIP n=${N} TEST] ${OUT_TEST} exists ---"
  else
    echo "--- [GEN n=${N} TEST] ${OUT_TEST} ---"
    run_gpu_guarded "${GEN_MIN_GB}" python wm_data/generate_teacher_data.py \
      --input "${SRC_TEST}" \
      --output "${OUT_TEST}" \
      --model "${TEACHER_MODEL}" \
      --watermark kgw \
      --context-width "${N}" \
      --seeding-scheme "${SEEDING_SCHEME}" \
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
  fi

  if [ -f "${OUT_TRAIN}" ] && [ "${OVERWRITE}" != "1" ]; then
    echo "--- [GEN SKIP n=${N} TRAIN] ${OUT_TRAIN} exists ---"
  else
    echo "--- [GEN n=${N} TRAIN] ${OUT_TRAIN} ---"
    run_gpu_guarded "${GEN_MIN_GB}" python wm_data/generate_teacher_data.py \
      --input "${SRC_TRAIN}" \
      --output "${OUT_TRAIN}" \
      --model "${TEACHER_MODEL}" \
      --watermark kgw \
      --context-width "${N}" \
      --seeding-scheme "${SEEDING_SCHEME}" \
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
  fi
}

eval_wm_ngram() {
  local N="$1"
  local MNAME="$2"
  local MPATH="$3"
  local NG_OUT="${OUT_DIR}/ngram/n${N}"
  local REC="${NG_OUT}/wm_audit/${MNAME}/ngram_eval_record.json"
  if [ -f "${REC}" ] && [ "${OVERWRITE}" != "1" ]; then
    echo "--- [WM AUDIT SKIP n=${N}] ${MNAME} ---"
    return 0
  fi
  echo "--- [WM AUDIT n=${N}] ${MNAME} ---"
  run_gpu_guarded "${EVAL_MIN_GB}" python warmup_debias/11_matched_distillation/eval_ngram_radioactivity.py \
    --model-name "${MNAME}" \
    --model-path "${MPATH}" \
    --teacher-model "${TEACHER_MODEL}" \
    --train-parquet "$(ngram_train_pq "${N}")" \
    --test-parquet "$(ngram_test_pq "${N}")" \
    --clean-eval-parquet "${CLEAN_TEST}" \
    --out-dir "${NG_OUT}/wm_audit" \
    --context-width "${N}" \
    --seeding-scheme "${SEEDING_SCHEME}" \
    --gamma "${GAMMA}" \
    --delta "${DELTA}" \
    --hash-key "${HASH_KEY}" \
    --gpu-memory-utilization "${EVAL_GPU_UTIL}" \
    --skip-lmeval \
    --seed "${SEED}"
}

eval_math_both() {
  local N="$1"
  local MNAME="$2"
  local MPATH="$3"
  local NG_OUT="${OUT_DIR}/ngram/n${N}"

  if [ ! -f "${NG_OUT}/eval_5shot/${MNAME}/math_5shot_metrics.json" ] || [ "${OVERWRITE}" = "1" ]; then
    echo "--- [5-Shot Completion n=${N}] ${MNAME} ---"
    run_gpu_guarded "${EVAL_MIN_GB}" python diagnostics/math_distill/eval_math_5shot.py \
      --model-name "${MNAME}" \
      --model-path "${MPATH}" \
      --data-dir "${DATA_DIR}" \
      --out-dir "${NG_OUT}/eval_5shot" \
      --benchmarks gsm8k svamp math500 \
      --prompt-mode completion \
      --gpu-memory-utilization "${EVAL_GPU_UTIL}"
  else
    echo "--- [5-Shot Completion SKIP n=${N}] ${MNAME} ---"
  fi

  if [ ! -f "${NG_OUT}/eval_chat/${MNAME}/math_5shot_metrics.json" ] || [ "${OVERWRITE}" = "1" ]; then
    echo "--- [5-Shot Chat n=${N}] ${MNAME} ---"
    run_gpu_guarded "${EVAL_MIN_GB}" python diagnostics/math_distill/eval_math_5shot.py \
      --model-name "${MNAME}" \
      --model-path "${MPATH}" \
      --data-dir "${DATA_DIR}" \
      --out-dir "${NG_OUT}/eval_chat" \
      --benchmarks gsm8k svamp \
      --prompt-mode chat \
      --gpu-memory-utilization "${EVAL_GPU_UTIL}"
  else
    echo "--- [5-Shot Chat SKIP n=${N}] ${MNAME} ---"
  fi
}

run_math_ngram_stage() {
  local N="$1"
  local POOL="$2"
  local TRAIN_PQ
  TRAIN_PQ="$(ngram_train_pq "${N}")"
  local VAN_NAME="math_n${N}_vanilla_s42"
  local MAT_NAME="math_n${N}_matched_p${N}_s42"

  echo "=== [Run n=${N}] Watermark-SFT + Ours-Matched (p=${N} + M2, B=16, P=${POOL}, lr=${MATCHED_LR}) ==="

  # 1. Reuse Base & Clean-SFT for n-gram watermark noise floor
  eval_wm_ngram "${N}" "base_qwen25_05b" "${STUDENT_MODEL}"
  if [ -f "${CKPT_ROOT}/math_clean_s42/hf_model/config.json" ]; then
    eval_wm_ngram "${N}" "math_clean_s42" "${CKPT_ROOT}/math_clean_s42/hf_model"
  fi

  # 2. Train & evaluate Watermark-SFT (n=N)
  if [ ! -f "${CKPT_ROOT}/${VAN_NAME}/hf_model/config.json" ] || [ "${OVERWRITE}" = "1" ]; then
    echo "--- [TRAIN Watermark-SFT n=${N}] ${VAN_NAME} ---"
    run_gpu_guarded 12 python warmup_debias/01_vanilla_sft_ctrl/train.py \
      --model-path "${STUDENT_MODEL}" \
      --train-file "${TRAIN_PQ}" \
      --output-dir "${CKPT_ROOT}/${VAN_NAME}" \
      --epochs "${EPOCHS}" \
      --batch-size 8 \
      --micro-batch-size "${MICRO_BS}" \
      --lr "${VANILLA_LR}" \
      --weight-decay 0.01 \
      --grad-clip 0.2 \
      --warmup-ratio 0.03 \
      --lr-schedule constant \
      --seed "${SEED}"
  else
    echo "--- [TRAIN SKIP] ${VAN_NAME} ---"
  fi
  eval_math_both "${N}" "${VAN_NAME}" "${CKPT_ROOT}/${VAN_NAME}/hf_model"
  eval_wm_ngram "${N}" "${VAN_NAME}" "${CKPT_ROOT}/${VAN_NAME}/hf_model"

  # 3. Train & evaluate Ours-Matched (p=N + M2, B=16, Pool=POOL, K=1, lr=1e-6)
  if [ ! -f "${CKPT_ROOT}/${MAT_NAME}/hf_model/config.json" ] || [ "${OVERWRITE}" = "1" ]; then
    echo "--- [TRAIN Ours-Matched n=${N} p=${N} B=16 P=${POOL} lr=${MATCHED_LR}] ${MAT_NAME} ---"
    run_gpu_guarded 12 python warmup_debias/11_matched_distillation/train.py \
      --model-path "${STUDENT_MODEL}" \
      --train-file "${TRAIN_PQ}" \
      --output-dir "${CKPT_ROOT}/${MAT_NAME}" \
      --epochs "${EPOCHS}" \
      --batch-size 16 \
      --micro-batch-size "${MICRO_BS}" \
      --lr "${MATCHED_LR}" \
      --weight-decay 0.01 \
      --grad-clip 0.2 \
      --warmup-ratio 0.03 \
      --lr-schedule constant \
      --num-partners 1 \
      --match-pool-size "${POOL}" \
      --prefix-len "${N}" \
      --stop-weight 1.0 \
      --seed "${SEED}"
  else
    echo "--- [TRAIN SKIP] ${MAT_NAME} ---"
  fi
  eval_math_both "${N}" "${MAT_NAME}" "${CKPT_ROOT}/${MAT_NAME}/hf_model"
  eval_wm_ngram "${N}" "${MAT_NAME}" "${CKPT_ROOT}/${MAT_NAME}/hf_model"
}

if has_stage "gen_n2"; then gen_math_ngram 2; fi
if has_stage "run_n2"; then run_math_ngram_stage 2 1024; fi
if has_stage "gen_n3"; then gen_math_ngram 3; fi
if has_stage "run_n3"; then run_math_ngram_stage 3 2048; fi

if has_stage "summary"; then
  echo "=== [Summary] Rendering MATH_NGRAM_SUMMARY.md ==="
  python diagnostics/math_distill/summarize_math_ngram.py \
    --out-dir "${OUT_DIR}" \
    --ckpt-root "${CKPT_ROOT}"
  cat "${OUT_DIR}/MATH_NGRAM_SUMMARY.md"
fi

echo "============================================================================"
echo "[Math CoT n-gram Probe] Finished $(date -Iseconds)"
echo "============================================================================"
