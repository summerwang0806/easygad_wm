#!/usr/bin/env bash
# ==============================================================================
# Higher-Order n-gram KGW (n=2, 3) Radioactivity & Matched Distillation Probe
# ==============================================================================
# Stages (select any subset via STAGES="..."):
#   - cov       : Pure-CPU offline coverage replay for n=1,2,3 across (B, Pool)
#                 schedules + corpus-wide theoretical ceiling (~2 min).
#   - gen_n2    : Generate KGW n=2 (concat, gamma=0.5, delta=3.0) Dolly-15k
#                 train (14,511) & held-out test (500) datasets via vLLM.
#   - train_n2  : Train & evaluate 4 models on n=2 data (+ Clean SFT neg ctrl):
#                   1) Vanilla SFT (measures true n=2 radioactivity!)
#                   2) Matched p=1, B=8, Pool=0 (mismatch control)
#                   3) Matched p=2, B=8, Pool=0 (exact 2-gram random batch)
#                   4) Matched p=2, B=16, Pool=1024 (exact 2-gram + PrefixBatchSampler)
#   - gen_n3    : Generate KGW n=3 (concat, gamma=0.5, delta=3.0) train & test.
#   - train_n3  : Train & evaluate 4 models on n=3 data (+ Clean SFT neg ctrl):
#                   1) Vanilla SFT (measures true n=3 radioactivity!)
#                   2) Matched p=1, B=8, Pool=0
#                   3) Matched p=2, B=16, Pool=1024
#                   4) Matched p=3, B=16, Pool=2048
#   - summary   : Render NGRAM_SUMMARY.md & ngram_summary.json.
#
# Recommended quick workflow on server (~/EasyGAD):
#   # 1. Run CPU coverage check first (~2 min):
#   STAGES="cov" bash warmup_debias/11_matched_distillation/run_ngram_probe.sh 6
#
#   # 2. Generate n=2 data & run n=2 probe (set HF_HUB_OFFLINE=1 for fast lm_eval):
#   HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 STAGES="gen_n2 train_n2 summary" \
#     bash warmup_debias/11_matched_distillation/run_ngram_probe.sh 6
#
#   # 3. Optional n=3 probe:
#   HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 STAGES="gen_n3 train_n3 summary" \
#     bash warmup_debias/11_matched_distillation/run_ngram_probe.sh 6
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

STAGES="${STAGES:-cov gen_n2 train_n2 summary}"
TEACHER_MODEL="${TEACHER_MODEL:-/app/public_models/Qwen2.5-14B-Instruct}"
STUDENT_MODEL="${STUDENT_MODEL:-/app/public_models/Qwen2.5-0.5B}"
SRC_TRAIN="${SRC_TRAIN:-data/dolly15k_qwen2_5_14b_clean_train.parquet}"
SRC_TEST="${SRC_TEST:-data/dolly15k_qwen2_5_14b_clean_test.parquet}"
N1_TRAIN="${N1_TRAIN:-data/dolly15k_qwen2_5_14b_kgw_gamma0.5_delta3_newtrain.parquet}"
N1_TEST="${N1_TEST:-data/dolly15k_qwen2_5_14b_kgw_gamma0.5_delta3_newtest.parquet}"
CLEAN_CTRL_CKPT="${CLEAN_CTRL_CKPT:-checkpoints/unified_sft/sft_u_clean_s42/hf_model}"
N1_VANILLA_CKPT="${N1_VANILLA_CKPT:-checkpoints/unified_sft/sft_u_vanilla_s42/hf_model}"
N1_MATCHED_P1_CKPT="${N1_MATCHED_P1_CKPT:-checkpoints/warmup_debias_matched/wd_11_matched_m2_b16_p256_k4_s42/hf_model}"

SEEDING_SCHEME="${SEEDING_SCHEME:-concat}"
GAMMA="${GAMMA:-0.5}"
DELTA="${DELTA:-3.0}"
HASH_KEY="${HASH_KEY:-15485863}"
SEED="${SEED:-42}"
MICRO_BS="${MICRO_BS:-4}"
GEN_GPU_UTIL="${GEN_GPU_UTIL:-0.80}"
EVAL_GPU_UTIL="${EVAL_GPU_UTIL:-0.45}"
GEN_BATCH_SIZE="${GEN_BATCH_SIZE:-16}"
GEN_NUM_GPUS="${GEN_NUM_GPUS:-1}"
SKIP_LMEVAL="${SKIP_LMEVAL:-0}"
OVERWRITE_TRAIN="${OVERWRITE_TRAIN:-0}"
OVERWRITE_EVAL="${OVERWRITE_EVAL:-0}"

M3_WEIGHT="${M3_WEIGHT:-0.1}"
M3_WINDOW="${M3_WINDOW:-8}"
M3_MIN_FUTURE="${M3_MIN_FUTURE:-4}"
M3_FUTURE_SKIP="${M3_FUTURE_SKIP:-1}"
M3_HEAD_LR="${M3_HEAD_LR:-1e-3}"
M3_HEAD_INIT="${M3_HEAD_INIT:-orthogonal}"

CKPT_ROOT="${CKPT_ROOT:-checkpoints/warmup_debias_ngram}"
OUT_DIR="${OUT_DIR:-diagnostics/results/matched_distillation/ngram_probe}"

mkdir -p "${CKPT_ROOT}" "${OUT_DIR}"
LOG_FILE="${OUT_DIR}/run_ngram_probe.log"
exec > >(tee -a "${LOG_FILE}") 2>&1

echo "============================================================================"
echo "[n-gram Probe] Started $(date -Iseconds) | GPU=${CUDA_VISIBLE_DEVICES}"
echo "  STAGES=${STAGES} | SCHEME=${SEEDING_SCHEME} | GAMMA=${GAMMA} | DELTA=${DELTA}"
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

gen_ngram_dataset() {
  local N="$1"
  local OUT_TRAIN="data/dolly15k_qwen2_5_14b_kgw_${SEEDING_SCHEME}_n${N}_gamma${GAMMA}_delta${DELTA}_train.parquet"
  local OUT_TEST="data/dolly15k_qwen2_5_14b_kgw_${SEEDING_SCHEME}_n${N}_gamma${GAMMA}_delta${DELTA}_test.parquet"

  if [ -f "${OUT_TEST}" ]; then
    echo "--- [GEN SKIP] ${OUT_TEST} exists ---"
  else
    echo "--- [GEN TEST n=${N}] ${OUT_TEST} ---"
    python wm_data/generate_teacher_data.py \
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
      --shard-size 128 \
      --num-gpus "${GEN_NUM_GPUS}" \
      --gpu-memory-utilization "${GEN_GPU_UTIL}" \
      --seed "${SEED}"
  fi

  if [ -f "${OUT_TRAIN}" ]; then
    echo "--- [GEN SKIP] ${OUT_TRAIN} exists ---"
  else
    echo "--- [GEN TRAIN n=${N}] ${OUT_TRAIN} ---"
    python wm_data/generate_teacher_data.py \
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
      --num-gpus "${GEN_NUM_GPUS}" \
      --gpu-memory-utilization "${GEN_GPU_UTIL}" \
      --seed "${SEED}"
  fi
}

ngram_train_pq() {
  local N="$1"
  if [ "${N}" = "1" ]; then
    echo "${N1_TRAIN}"
  else
    echo "data/dolly15k_qwen2_5_14b_kgw_${SEEDING_SCHEME}_n${N}_gamma${GAMMA}_delta${DELTA}_train.parquet"
  fi
}

ngram_test_pq() {
  local N="$1"
  if [ "${N}" = "1" ]; then
    echo "${N1_TEST}"
  else
    echo "data/dolly15k_qwen2_5_14b_kgw_${SEEDING_SCHEME}_n${N}_gamma${GAMMA}_delta${DELTA}_test.parquet"
  fi
}

eval_ngram_model() {
  local N="$1"
  local MODEL_NAME="$2"
  local MODEL_PATH="$3"
  local TRAIN_PQ
  local TEST_PQ
  TRAIN_PQ="$(ngram_train_pq "${N}")"
  TEST_PQ="$(ngram_test_pq "${N}")"
  local EXTRA=()
  [ "${SKIP_LMEVAL}" = "1" ] && EXTRA+=(--skip-lmeval)
  [ "${OVERWRITE_EVAL}" = "1" ] && EXTRA+=(--overwrite)

  echo "--- [EVAL n=${N}] ${MODEL_NAME} ---"
  python warmup_debias/11_matched_distillation/eval_ngram_radioactivity.py \
    --model-name "${MODEL_NAME}" \
    --model-path "${MODEL_PATH}" \
    --teacher-model "${TEACHER_MODEL}" \
    --train-parquet "${TRAIN_PQ}" \
    --test-parquet "${TEST_PQ}" \
    --clean-eval-parquet "${SRC_TEST}" \
    --out-dir "${OUT_DIR}/n${N}" \
    --context-width "${N}" \
    --seeding-scheme "${SEEDING_SCHEME}" \
    --gamma "${GAMMA}" \
    --delta "${DELTA}" \
    --hash-key "${HASH_KEY}" \
    --gpu-memory-utilization "${EVAL_GPU_UTIL}" \
    --seed "${SEED}" \
    "${EXTRA[@]}"
}

train_vanilla_ngram() {
  local N="$1"
  local MODEL_NAME="$2"
  local TRAIN_PQ
  TRAIN_PQ="$(ngram_train_pq "${N}")"
  local RUN_DIR="${CKPT_ROOT}/${MODEL_NAME}"
  local HF_DIR="${RUN_DIR}/hf_model"

  if [ -f "${HF_DIR}/config.json" ] && [ "${OVERWRITE_TRAIN}" != "1" ]; then
    echo "--- [TRAIN SKIP] ${MODEL_NAME} ---"
  else
    echo "--- [TRAIN VANILLA n=${N}] ${MODEL_NAME} ---"
    python warmup_debias/01_vanilla_sft_ctrl/train.py \
      --model-path "${STUDENT_MODEL}" \
      --train-file "${TRAIN_PQ}" \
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
  [ -f "${RUN_DIR}/train_summary.json" ] && mkdir -p "${OUT_DIR}/n${N}/${MODEL_NAME}" && cp "${RUN_DIR}/train_summary.json" "${OUT_DIR}/n${N}/${MODEL_NAME}/train_summary.json"
  eval_ngram_model "${N}" "${MODEL_NAME}" "${HF_DIR}"
}

train_matched_ngram() {
  local N="$1"
  local MODEL_NAME="$2"
  local PREFIX_LEN="$3"
  local BSZ="$4"
  local POOL="$5"
  local LR="$6"
  local TRAIN_PQ
  TRAIN_PQ="$(ngram_train_pq "${N}")"
  local RUN_DIR="${CKPT_ROOT}/${MODEL_NAME}"
  local HF_DIR="${RUN_DIR}/hf_model"

  if [ -f "${HF_DIR}/config.json" ] && [ "${OVERWRITE_TRAIN}" != "1" ]; then
    echo "--- [TRAIN SKIP] ${MODEL_NAME} ---"
  else
    echo "--- [TRAIN MATCHED n=${N} p=${PREFIX_LEN} B=${BSZ} Pool=${POOL}] ${MODEL_NAME} ---"
    python warmup_debias/11_matched_distillation/train.py \
      --model-path "${STUDENT_MODEL}" \
      --train-file "${TRAIN_PQ}" \
      --output-dir "${RUN_DIR}" \
      --epochs 1 \
      --batch-size "${BSZ}" \
      --micro-batch-size "${MICRO_BS}" \
      --lr "${LR}" \
      --weight-decay 0.01 \
      --grad-clip 0.2 \
      --warmup-ratio 0.03 \
      --lr-schedule constant \
      --num-partners 1 \
      --match-pool-size "${POOL}" \
      --prefix-len "${PREFIX_LEN}" \
      --stop-weight 1.0 \
      --seed "${SEED}"
  fi
  [ -f "${RUN_DIR}/train_summary.json" ] && mkdir -p "${OUT_DIR}/n${N}/${MODEL_NAME}" && cp "${RUN_DIR}/train_summary.json" "${OUT_DIR}/n${N}/${MODEL_NAME}/train_summary.json"
  eval_ngram_model "${N}" "${MODEL_NAME}" "${HF_DIR}"
}

train_matched_m3_ngram() {
  local N="$1"
  local MODEL_NAME="$2"
  local PREFIX_LEN="$3"
  local BSZ="$4"
  local POOL="$5"
  local LR="$6"
  local TRAIN_PQ
  TRAIN_PQ="$(ngram_train_pq "${N}")"
  local RUN_DIR="${CKPT_ROOT}/${MODEL_NAME}"
  local HF_DIR="${RUN_DIR}/hf_model"

  if [ -f "${HF_DIR}/config.json" ] && [ "${OVERWRITE_TRAIN}" != "1" ]; then
    echo "--- [TRAIN SKIP] ${MODEL_NAME} ---"
  else
    echo "--- [TRAIN MATCHED+M3 n=${N} p=${PREFIX_LEN} B=${BSZ} Pool=${POOL} m3=${M3_WEIGHT} head_lr=${M3_HEAD_LR}] ${MODEL_NAME} ---"
    python warmup_debias/11_matched_distillation/train.py \
      --model-path "${STUDENT_MODEL}" \
      --train-file "${TRAIN_PQ}" \
      --output-dir "${RUN_DIR}" \
      --epochs 1 \
      --batch-size "${BSZ}" \
      --micro-batch-size "${MICRO_BS}" \
      --lr "${LR}" \
      --weight-decay 0.01 \
      --grad-clip 0.2 \
      --warmup-ratio 0.03 \
      --lr-schedule constant \
      --num-partners 1 \
      --match-pool-size "${POOL}" \
      --prefix-len "${PREFIX_LEN}" \
      --stop-weight 1.0 \
      --m3-weight "${M3_WEIGHT}" \
      --m3-window "${M3_WINDOW}" \
      --m3-min-future "${M3_MIN_FUTURE}" \
      --m3-future-skip "${M3_FUTURE_SKIP}" \
      --m3-head-lr "${M3_HEAD_LR}" \
      --m3-head-init "${M3_HEAD_INIT}" \
      --seed "${SEED}"
  fi
  [ -f "${RUN_DIR}/train_summary.json" ] && mkdir -p "${OUT_DIR}/n${N}/${MODEL_NAME}" && cp "${RUN_DIR}/train_summary.json" "${OUT_DIR}/n${N}/${MODEL_NAME}/train_summary.json"
  eval_ngram_model "${N}" "${MODEL_NAME}" "${HF_DIR}"
}

train_ls_ngram() {
  local N="$1"
  local MODEL_NAME="$2"
  local TRAIN_PQ
  TRAIN_PQ="$(ngram_train_pq "${N}")"
  local RUN_DIR="${CKPT_ROOT}/${MODEL_NAME}"
  local HF_DIR="${RUN_DIR}/hf_model"

  if [ -f "${HF_DIR}/config.json" ] && [ "${OVERWRITE_TRAIN}" != "1" ]; then
    echo "--- [TRAIN SKIP] ${MODEL_NAME} ---"
  else
    echo "--- [TRAIN LABEL SMOOTHING n=${N}] ${MODEL_NAME} ---"
    python baselines/label_smoothing/train.py \
      --model-path "${STUDENT_MODEL}" \
      --train-file "${TRAIN_PQ}" \
      --output-dir "${RUN_DIR}" \
      --epochs 1 \
      --batch-size 8 \
      --micro-batch-size "${MICRO_BS}" \
      --lr 1e-6 \
      --weight-decay 0.01 \
      --grad-clip 0.2 \
      --warmup-ratio 0.03 \
      --lr-schedule constant \
      --label-smoothing 0.1 \
      --seed "${SEED}"
  fi
  [ -f "${RUN_DIR}/train_summary.json" ] && mkdir -p "${OUT_DIR}/n${N}/${MODEL_NAME}" && cp "${RUN_DIR}/train_summary.json" "${OUT_DIR}/n${N}/${MODEL_NAME}/train_summary.json"
  eval_ngram_model "${N}" "${MODEL_NAME}" "${HF_DIR}"
}

train_up_dipper_ngram() {
  local N="$1"
  local MODEL_NAME="$2"
  local TRAIN_PQ
  TRAIN_PQ="$(ngram_train_pq "${N}")"
  local UP_PQ="data/dolly15k_qwen2_5_14b_kgw_${SEEDING_SCHEME}_n${N}_gamma${GAMMA}_delta${DELTA}_up_dipper_train.parquet"
  local RUN_DIR="${CKPT_ROOT}/${MODEL_NAME}"
  local HF_DIR="${RUN_DIR}/hf_model"

  if [ -f "${UP_PQ}" ]; then
    echo "--- [UP DIPPER PARAPHRASE SKIP] ${UP_PQ} exists ---"
  else
    echo "--- [UP DIPPER PARAPHRASE n=${N}] ${TRAIN_PQ} -> ${UP_PQ} ---"
    python baseline_acl/paraphrase_up.py \
      --input "${TRAIN_PQ}" \
      --output "${UP_PQ}" \
      --num-gpus 1 \
      --dtype bfloat16 \
      --seed "${SEED}"
  fi

  if [ -f "${HF_DIR}/config.json" ] && [ "${OVERWRITE_TRAIN}" != "1" ]; then
    echo "--- [TRAIN SKIP] ${MODEL_NAME} ---"
  else
    echo "--- [TRAIN UP-DIPPER SFT n=${N}] ${MODEL_NAME} ---"
    python warmup_debias/01_vanilla_sft_ctrl/train.py \
      --model-path "${STUDENT_MODEL}" \
      --train-file "${UP_PQ}" \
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
  [ -f "${RUN_DIR}/train_summary.json" ] && mkdir -p "${OUT_DIR}/n${N}/${MODEL_NAME}" && cp "${RUN_DIR}/train_summary.json" "${OUT_DIR}/n${N}/${MODEL_NAME}/train_summary.json"
  eval_ngram_model "${N}" "${MODEL_NAME}" "${HF_DIR}"
}

# Stage 1: CPU self-tests + offline n=1,2,3 coverage replay
if has_stage "cov"; then
  echo "=== [STAGE COV] CPU Self-Tests & n=1,2,3 Offline Coverage Replay ==="
  python warmup_debias/11_matched_distillation/loss.py
  python warmup_debias/11_matched_distillation/eval_ngram_radioactivity.py --self-test
  python warmup_debias/11_matched_distillation/diag_ngram_coverage.py \
    --train-file "${SRC_TRAIN}" \
    --tokenizer "${STUDENT_MODEL}" \
    --prefix-lens 1 2 3 \
    --seed "${SEED}" \
    --out-dir "${OUT_DIR}"
fi

# Stage 2: Generate n=2 watermarked Dolly-15k datasets
if has_stage "gen_n2"; then
  echo "=== [STAGE GEN_N2] Generating KGW n=2 (${SEEDING_SCHEME}) Datasets ==="
  gen_ngram_dataset 2
fi

# Stage 3: Train & evaluate n=2 probe suite
if has_stage "train_n2"; then
  echo "=== [STAGE TRAIN_N2] Training & Evaluating KGW n=2 Probe Suite ==="
  if [ -f "${CLEAN_CTRL_CKPT}/config.json" ]; then
    eval_ngram_model 2 "clean_ctrl_on_n2_s${SEED}" "${CLEAN_CTRL_CKPT}"
  fi
  train_vanilla_ngram 2 "n2_vanilla_b8_s${SEED}"
  train_matched_ngram 2 "n2_matched_p1_b8_p0_s${SEED}" 1 8 0 1e-6
  train_matched_ngram 2 "n2_matched_p2_b8_p0_s${SEED}" 2 8 0 1e-6
  train_matched_ngram 2 "n2_matched_p2_b16_p1024_s${SEED}" 2 16 1024 1.5e-6
fi

# Stage 4: Generate n=3 watermarked Dolly-15k datasets
if has_stage "gen_n3"; then
  echo "=== [STAGE GEN_N3] Generating KGW n=3 (${SEEDING_SCHEME}) Datasets ==="
  gen_ngram_dataset 3
fi

# Stage 5: Train & evaluate n=3 probe suite
if has_stage "train_n3"; then
  echo "=== [STAGE TRAIN_N3] Training & Evaluating KGW n=3 Probe Suite ==="
  if [ -f "${CLEAN_CTRL_CKPT}/config.json" ]; then
    eval_ngram_model 3 "clean_ctrl_on_n3_s${SEED}" "${CLEAN_CTRL_CKPT}"
  fi
  train_vanilla_ngram 3 "n3_vanilla_b8_s${SEED}"
  train_matched_ngram 3 "n3_matched_p1_b8_p0_s${SEED}" 1 8 0 1e-6
  train_matched_ngram 3 "n3_matched_p2_b16_p1024_s${SEED}" 2 16 1024 1.5e-6
  train_matched_ngram 3 "n3_matched_p3_b16_p2048_s${SEED}" 3 16 2048 1.5e-6
fi

# Stage 5a: Single focused M3 validation on KGW n=3 (M1 + M2 + M3, p=3, B=16, Pool=2048)
if has_stage "train_n3_m3"; then
  echo "=== [STAGE TRAIN_N3_M3] Training & Evaluating M1+M2+M3 on KGW n=3 ==="
  M3_MODEL_NAME="${M3_MODEL_NAME:-n3_matched_p3_b16_p2048_m3_s${SEED}}"
  train_matched_m3_ngram 3 "${M3_MODEL_NAME}" 3 16 2048 1.5e-6
fi

# Stage 5b: Universal n-agnostic Matched (p=3, B=16, Pool=2048) across n=1, 2, 3
# Proves a SINGLE fixed configuration (zero knowledge of teacher's n) cancels all n <= 3!
if has_stage "universal_p3"; then
  echo "=== [STAGE UNIVERSAL_P3] Single Fixed n-Agnostic Matched (p=3, B=16, P=2048) on n=1, 2, 3 ==="
  # n=1 reference baselines under identical eval_ngram_radioactivity protocol (reuses existing checkpoints)
  if [ -f "${CLEAN_CTRL_CKPT}/config.json" ]; then
    eval_ngram_model 1 "clean_ctrl_on_n1_s${SEED}" "${CLEAN_CTRL_CKPT}"
  fi
  if [ -f "${N1_VANILLA_CKPT}/config.json" ]; then
    eval_ngram_model 1 "n1_vanilla_b8_s${SEED}" "${N1_VANILLA_CKPT}"
  else
    train_vanilla_ngram 1 "n1_vanilla_b8_s${SEED}"
  fi
  if [ -f "${N1_MATCHED_P1_CKPT}/config.json" ]; then
    eval_ngram_model 1 "n1_matched_p1_m2_s${SEED}" "${N1_MATCHED_P1_CKPT}"
  fi
  # Universal p=3 on n=1, n=2, (and n=3 if not already done)
  train_matched_ngram 1 "n1_matched_p3_b16_p2048_s${SEED}" 3 16 2048 1.5e-6
  train_matched_ngram 2 "n2_matched_p3_b16_p2048_s${SEED}" 3 16 2048 1.5e-6
  train_matched_ngram 3 "n3_matched_p3_b16_p2048_s${SEED}" 3 16 2048 1.5e-6
fi

# Stage 5c: Label Smoothing (eps=0.1) baseline on n=2 and n=3 (~20 min total)
if has_stage "ls_n23"; then
  echo "=== [STAGE LS_N23] Label Smoothing (eps=0.1) Baseline on KGW n=2, 3 ==="
  train_ls_ngram 2 "n2_ls_eps0.1_b8_s${SEED}"
  train_ls_ngram 3 "n3_ls_eps0.1_b8_s${SEED}"
fi

# Stage 5d: UP (DIPPER) baseline on n=2 and n=3 (paraphrase + Vanilla SFT + eval)
if has_stage "up_n23"; then
  echo "=== [STAGE UP_N23] UP (DIPPER) Baseline on KGW n=2, 3 ==="
  train_up_dipper_ngram 2 "n2_up_dipper_b8_s${SEED}"
  train_up_dipper_ngram 3 "n3_up_dipper_b8_s${SEED}"
fi

# Stage 5e: Parameter-Space Weight Displacement (Move Along w) & Unified-Radius Basin Geometry (~15 min)
if has_stage "basin_geom"; then
  echo "=== [STAGE BASIN_GEOM] n=2, 3 Weight-Space Move & Unified-Radius Basin Scan ==="
  python warmup_debias/11_matched_distillation/eval_ngram_basin_geometry.py --self-test
  python warmup_debias/11_matched_distillation/eval_ngram_basin_geometry.py \
    --ns 2 3 \
    --base-model "${STUDENT_MODEL}" \
    --teacher-model "${TEACHER_MODEL}" \
    --clean-ckpt "${CLEAN_CTRL_CKPT}" \
    --ckpt-root "${CKPT_ROOT}" \
    --out-dir "${OUT_DIR}" \
    --seeding-scheme "${SEEDING_SCHEME}" \
    --gamma "${GAMMA}" \
    --delta "${DELTA}" \
    --hash-key "${HASH_KEY}" \
    --seed "${SEED}"
fi

# Stage 6: Summary
if has_stage "summary"; then
  echo "=== [STAGE SUMMARY] Rendering NGRAM_SUMMARY.md ==="
  python warmup_debias/11_matched_distillation/summarize_ngram_probe.py \
    --out-dir "${OUT_DIR}" \
    --seed "${SEED}"
fi

echo "============================================================================"
echo "[n-gram Probe] DONE $(date -Iseconds)"
echo "  1. Offline Coverage Report : ${OUT_DIR}/NGRAM_COVERAGE_REPORT.md"
echo "  2. n=2,3 Summary Table     : ${OUT_DIR}/NGRAM_SUMMARY.md"
echo "============================================================================"
