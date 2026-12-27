#!/usr/bin/env bash
# ==============================================================================
# Non-KGW Cross-Watermark Verification: SynthID-Text (Tournament Sampling)
# ==============================================================================
# Stages (select any subset via STAGES="..."):
#   - test    : CPU self-tests for wm_data/synthid.py & eval_synthid_radioactivity.py
#   - gen     : Generate SynthID-Text (m=30, context_width=1) Dolly-15k test & train
#               via vLLM (fast sparse active-support tournament).
#   - train   : Evaluate Clean SFT neg ctrl + train & evaluate 4 student models:
#                 1) synthid_vanilla_b8_s42               (Vanilla SFT: measures true SynthID radioactivity)
#                 2) synthid_matched_p1_b8_p0_s42         (Matched M1, p=1, B=8, P=0, K=1)
#                 3) synthid_matched_p1_b16_p256_k4_s42   (Matched M1+M2, p=1, B=16, P=256, K=4)
#                 4) synthid_matched_p3_b16_p2048_s42     (Universal n-agnostic p=3, B=16, P=2048, K=1)
#   - summary : Render SYNTHID_SUMMARY.md & synthid_summary.json.
#
# Recommended workflow on server (~/EasyGAD):
#   HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 EVAL_GPU_UTIL=0.35 STAGES="test gen train summary" \
#     bash warmup_debias/11_matched_distillation/run_synthid_probe.sh 3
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

STAGES="${STAGES:-test gen train summary}"
TEACHER_MODEL="${TEACHER_MODEL:-/app/public_models/Qwen2.5-14B-Instruct}"
STUDENT_MODEL="${STUDENT_MODEL:-/app/public_models/Qwen2.5-0.5B}"
SRC_TRAIN="${SRC_TRAIN:-data/dolly15k_qwen2_5_14b_clean_train.parquet}"
SRC_TEST="${SRC_TEST:-data/dolly15k_qwen2_5_14b_clean_test.parquet}"
CLEAN_CTRL_CKPT="${CLEAN_CTRL_CKPT:-checkpoints/unified_sft/sft_u_clean_s42/hf_model}"

NUM_LAYERS="${NUM_LAYERS:-30}"
CTX_WIDTH="${CTX_WIDTH:-1}"
SEEDING_SCHEME="${SEEDING_SCHEME:-concat}"
HASH_KEY="${HASH_KEY:-15485863}"
SEED="${SEED:-42}"
MICRO_BS="${MICRO_BS:-4}"
GEN_GPU_UTIL="${GEN_GPU_UTIL:-0.75}"
EVAL_GPU_UTIL="${EVAL_GPU_UTIL:-0.35}"
GEN_BATCH_SIZE="${GEN_BATCH_SIZE:-16}"
GEN_NUM_GPUS="${GEN_NUM_GPUS:-1}"
SKIP_LMEVAL="${SKIP_LMEVAL:-0}"
OVERWRITE_TRAIN="${OVERWRITE_TRAIN:-0}"
OVERWRITE_EVAL="${OVERWRITE_EVAL:-0}"

OUT_TRAIN="data/dolly15k_qwen2_5_14b_synthid_m${NUM_LAYERS}_n${CTX_WIDTH}_train.parquet"
OUT_TEST="data/dolly15k_qwen2_5_14b_synthid_m${NUM_LAYERS}_n${CTX_WIDTH}_test.parquet"

CKPT_ROOT="${CKPT_ROOT:-checkpoints/warmup_debias_synthid}"
OUT_DIR="${OUT_DIR:-diagnostics/results/matched_distillation/synthid_probe}"

mkdir -p "${CKPT_ROOT}" "${OUT_DIR}"
LOG_FILE="${OUT_DIR}/run_synthid_probe.log"
exec > >(tee -a "${LOG_FILE}") 2>&1

echo "============================================================================"
echo "[SynthID Probe] Started $(date -Iseconds) | GPU=${CUDA_VISIBLE_DEVICES}"
echo "  STAGES=${STAGES} | m=${NUM_LAYERS} | n=${CTX_WIDTH} | KEY=${HASH_KEY}"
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

eval_synthid_model() {
  local MODEL_NAME="$1"
  local MODEL_PATH="$2"
  local EXTRA=()
  [ "${SKIP_LMEVAL}" = "1" ] && EXTRA+=(--skip-lmeval)
  [ "${OVERWRITE_EVAL}" = "1" ] && EXTRA+=(--overwrite)

  echo "--- [EVAL SynthID] ${MODEL_NAME} ---"
  local ATTEMPT=1
  while true; do
    if python warmup_debias/11_matched_distillation/eval_synthid_radioactivity.py \
      --model-name "${MODEL_NAME}" \
      --model-path "${MODEL_PATH}" \
      --teacher-model "${TEACHER_MODEL}" \
      --train-parquet "${OUT_TRAIN}" \
      --test-parquet "${OUT_TEST}" \
      --clean-eval-parquet "${SRC_TEST}" \
      --out-dir "${OUT_DIR}" \
      --num-layers "${NUM_LAYERS}" \
      --context-width "${CTX_WIDTH}" \
      --seeding-scheme "${SEEDING_SCHEME}" \
      --hash-key "${HASH_KEY}" \
      --gpu-memory-utilization "${EVAL_GPU_UTIL}" \
      --seed "${SEED}" \
      "${EXTRA[@]}"; then
      break
    fi
    if [ "${ATTEMPT}" -ge 3 ]; then
      echo "[ERROR] eval_synthid_radioactivity failed after ${ATTEMPT} attempts for ${MODEL_NAME}"
      return 1
    fi
    echo "[WARN] eval_synthid_radioactivity failed (attempt ${ATTEMPT}/3) for ${MODEL_NAME}; retrying in 20s..."
    ATTEMPT=$((ATTEMPT + 1))
    sleep 20
  done
}

train_vanilla_synthid() {
  local MODEL_NAME="$1"
  local RUN_DIR="${CKPT_ROOT}/${MODEL_NAME}"
  local HF_DIR="${RUN_DIR}/hf_model"

  if [ -f "${HF_DIR}/config.json" ] && [ "${OVERWRITE_TRAIN}" != "1" ]; then
    echo "--- [TRAIN SKIP] ${MODEL_NAME} ---"
  else
    echo "--- [TRAIN VANILLA SynthID] ${MODEL_NAME} ---"
    python warmup_debias/01_vanilla_sft_ctrl/train.py \
      --model-path "${STUDENT_MODEL}" \
      --train-file "${OUT_TRAIN}" \
      --output-dir "${RUN_DIR}" \
      --epochs 1 \
      --batch-size 8 \
      --micro-batch-size "${MICRO_BS}" \
      --lr 1e-6 \
      --weight-decay 0.01 \
      --grad-clip 0.2 \
      --warmup-ratio 0.03 \
      --lr-schedule constant \
      --seed "${SEED}"
  fi
  [ -f "${RUN_DIR}/train_summary.json" ] && mkdir -p "${OUT_DIR}/${MODEL_NAME}" && cp "${RUN_DIR}/train_summary.json" "${OUT_DIR}/${MODEL_NAME}/train_summary.json"
  eval_synthid_model "${MODEL_NAME}" "${HF_DIR}"
}

train_matched_synthid() {
  local MODEL_NAME="$1"
  local PREFIX_LEN="$2"
  local BSZ="$3"
  local POOL="$4"
  local NUM_PARTNERS="$5"
  local LR="$6"
  shift 6
  local EXTRA_TRAIN=("$@")
  local RUN_DIR="${CKPT_ROOT}/${MODEL_NAME}"
  local HF_DIR="${RUN_DIR}/hf_model"

  if [ -f "${HF_DIR}/config.json" ] && [ "${OVERWRITE_TRAIN}" != "1" ]; then
    echo "--- [TRAIN SKIP] ${MODEL_NAME} ---"
  else
    echo "--- [TRAIN MATCHED SynthID p=${PREFIX_LEN} B=${BSZ} P=${POOL} K=${NUM_PARTNERS} extra=${EXTRA_TRAIN[*]:-none}] ${MODEL_NAME} ---"
    python warmup_debias/11_matched_distillation/train.py \
      --model-path "${STUDENT_MODEL}" \
      --train-file "${OUT_TRAIN}" \
      --output-dir "${RUN_DIR}" \
      --epochs 1 \
      --batch-size "${BSZ}" \
      --micro-batch-size "${MICRO_BS}" \
      --lr "${LR}" \
      --weight-decay 0.01 \
      --grad-clip 0.2 \
      --warmup-ratio 0.03 \
      --lr-schedule constant \
      --num-partners "${NUM_PARTNERS}" \
      --match-pool-size "${POOL}" \
      --prefix-len "${PREFIX_LEN}" \
      --stop-weight 1.0 \
      --seed "${SEED}" \
      "${EXTRA_TRAIN[@]}"
  fi
  [ -f "${RUN_DIR}/train_summary.json" ] && mkdir -p "${OUT_DIR}/${MODEL_NAME}" && cp "${RUN_DIR}/train_summary.json" "${OUT_DIR}/${MODEL_NAME}/train_summary.json"
  eval_synthid_model "${MODEL_NAME}" "${HF_DIR}"
}

# Stage 1: CPU self-tests
if has_stage "test"; then
  echo "=== [STAGE TEST] SynthID-Text Self-Tests ==="
  python wm_data/synthid.py
  python warmup_debias/11_matched_distillation/eval_synthid_radioactivity.py --self-test
fi

# Stage 2: Generate SynthID-Text Dolly-15k datasets
if has_stage "gen"; then
  echo "=== [STAGE GEN] Generating SynthID-Text (m=${NUM_LAYERS}, n=${CTX_WIDTH}) Datasets ==="
  if [ -f "${OUT_TEST}" ]; then
    echo "--- [GEN SKIP] ${OUT_TEST} exists ---"
  else
    python wm_data/generate_teacher_data.py \
      --input "${SRC_TEST}" \
      --output "${OUT_TEST}" \
      --model "${TEACHER_MODEL}" \
      --watermark synthid \
      --synthid-layers "${NUM_LAYERS}" \
      --context-width "${CTX_WIDTH}" \
      --seeding-scheme "${SEEDING_SCHEME}" \
      --hash-key "${HASH_KEY}" \
      --batch-size "${GEN_BATCH_SIZE}" \
      --shard-size 128 \
      --num-gpus "${GEN_NUM_GPUS}" \
      --gpu-memory-utilization "${GEN_GPU_UTIL}" \
      --seed "${SEED}"
  fi
  if [ -f "${OUT_TRAIN}" ]; then
    echo "--- [GEN SKIP] ${OUT_TRAIN} exists ---"
  else
    python wm_data/generate_teacher_data.py \
      --input "${SRC_TRAIN}" \
      --output "${OUT_TRAIN}" \
      --model "${TEACHER_MODEL}" \
      --watermark synthid \
      --synthid-layers "${NUM_LAYERS}" \
      --context-width "${CTX_WIDTH}" \
      --seeding-scheme "${SEEDING_SCHEME}" \
      --hash-key "${HASH_KEY}" \
      --batch-size "${GEN_BATCH_SIZE}" \
      --shard-size 256 \
      --num-gpus "${GEN_NUM_GPUS}" \
      --gpu-memory-utilization "${GEN_GPU_UTIL}" \
      --seed "${SEED}"
  fi
fi

# Stage 3: Train & evaluate SynthID probe suite
if has_stage "train"; then
  echo "=== [STAGE TRAIN] Training & Evaluating SynthID-Text Probe Suite ==="
  if [ -f "${CLEAN_CTRL_CKPT}/config.json" ]; then
    eval_synthid_model "clean_ctrl_on_synthid_s${SEED}" "${CLEAN_CTRL_CKPT}"
  fi
  train_vanilla_synthid "synthid_vanilla_b8_s${SEED}"
  train_matched_synthid "synthid_matched_p1_b8_p0_s${SEED}" 1 8 0 1 1e-6
  train_matched_synthid "synthid_matched_gain_p1_s${SEED}" 1 16 256 4 1.5e-6 --match-pool-policy gain
  train_matched_synthid "synthid_matched_rb_p1_s${SEED}" 1 16 256 4 1.5e-6 --match-pool-policy gain --pair-dedupe rb_cross
  train_matched_synthid "synthid_matched_rb_p3_s${SEED}" 3 16 2048 1 1.5e-6 --match-pool-policy gain --pair-dedupe rb_cross
fi

# Stage 4: Summary
if has_stage "summary"; then
  echo "=== [STAGE SUMMARY] Rendering SYNTHID_SUMMARY.md ==="
  python warmup_debias/11_matched_distillation/summarize_synthid_probe.py \
    --out-dir "${OUT_DIR}" \
    --seed "${SEED}" \
    --num-layers "${NUM_LAYERS}" \
    --context-width "${CTX_WIDTH}"
fi

echo "============================================================================"
echo "[SynthID Probe] DONE $(date -Iseconds)"
echo "  SynthID Summary Table : ${OUT_DIR}/SYNTHID_SUMMARY.md"
echo "============================================================================"
