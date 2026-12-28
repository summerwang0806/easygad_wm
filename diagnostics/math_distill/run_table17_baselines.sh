#!/usr/bin/env bash
# ==============================================================================
# Table 17 — GSM8K Math CoT Baseline Comparison Suite (KGW n=1, Qwen2.5-0.5B)
# ==============================================================================
# Runs all 9 SFT watermark-removal baselines on the GSM8K Math CoT dataset
# (7,473 train traces from Qwen2.5-14B-Instruct -> Qwen2.5-0.5B, 2 epochs,
# KGW n=1, gamma=0.5, delta=3.0, seed=42) under the exact same single-model
# evaluation protocol as Table 16 Panel A:
#   - Watermark Detection (Single 0.5B): Black-Box (Full z, Sander z) +
#     Open-Weight (orig. z, orig. TPR@5%, train z) + Clean NLL + Sev. Rep.
#   - Math Reasoning (5-Shot greedy pass@1): Chat (GSM8K, SVAMP) +
#     Completion (GSM8K, SVAMP, MATH-500)
#
# Supported METHODS (space-separated list or preset):
#   Presets:
#     fast    -> prune10 prune20 ls npo wn          (~25-30 min on 1 GPU!)
#     rewrite -> b4 sira up tp                      (data-rewriting + 2ep SFT)
#     all     -> prune10 prune20 ls npo wn b4 sira up tp
#   Individual keys:
#     prune10  : Unstructured Magnitude Pruning 10% (post-distill, ~5s)
#     prune20  : Unstructured Magnitude Pruning 20% (post-distill, ~5s)
#     ls       : Label Smoothing SFT eps=0.1        (during-distill, 2 epochs)
#     npo      : NPO Unlearning beta=0.1, 200 steps (post-distill)
#     wn       : ACL Watermark Neutralization s=2.5 (post-distill inference patch)
#     b4       : B4 Black-Box Proxy Scrubbing + SFT (before-distill)
#     sira     : SIRA Self-Info Top-25% Rewrite+SFT (before-distill)
#     up       : UP (DIPPER T5-XXL) Paraphrase+SFT  (before-distill)
#     tp       : TP Targeted Paraphrase s=2.5 + SFT (before-distill)
#
# Supported STAGES (space-separated, default: all 5):
#   prep       : Rewrite data (b4/sira/up/tp) and/or extract ACL rules (wn/tp)
#   train      : Train SFT / NPO / Pruning checkpoints
#   eval_math  : 5-shot Completion (GSM8K/SVAMP/MATH-500) + Chat (GSM8K/SVAMP)
#   eval_wm    : Single-0.5B BB Full/Sander + OW orig/train + Clean NLL + SevRep
#   summary    : Render TABLE17_MATH_BASELINES_SUMMARY.md + table17_latex_rows.tex
#
# Usage on server (~/EasyGAD):
#   # 0. Dry-run check (0 GPU, 1s):
#   DRY_RUN=1 METHODS="all" bash diagnostics/math_distill/run_table17_baselines.sh 0
#
#   # 1. Fast wave on GPU 0 (5 baselines in ~25-30 min):
#   METHODS="fast" bash diagnostics/math_distill/run_table17_baselines.sh 0
#
#   # 2. Run heavy pre-distillation rewriting baselines in parallel across GPUs:
#   METHODS="b4"   bash diagnostics/math_distill/run_table17_baselines.sh 1 &
#   METHODS="sira" bash diagnostics/math_distill/run_table17_baselines.sh 2 &
#   METHODS="up"   bash diagnostics/math_distill/run_table17_baselines.sh 3,4 &
#   METHODS="tp"   bash diagnostics/math_distill/run_table17_baselines.sh 5 &
#
#   # 3. Refresh combined Table 17 Markdown + LaTeX rows anytime (CPU, 1s):
#   STAGES="summary" bash diagnostics/math_distill/run_table17_baselines.sh 0
# ==============================================================================
set -euo pipefail
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export VLLM_USE_V1=0

GPU_ID="${1:-${CUDA_VISIBLE_DEVICES:-0}}"
PRIMARY_GPU="${GPU_ID%%,*}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${REPO_DIR}"

if [ "${DRY_RUN:-0}" != "1" ]; then
  if [ -f "/app/wwx/miniconda3/etc/profile.d/conda.sh" ]; then
    # shellcheck disable=SC1091
    source "/app/wwx/miniconda3/etc/profile.d/conda.sh"
    conda activate wm
  elif [ -f "${HOME}/miniconda3/etc/profile.d/conda.sh" ]; then
    # shellcheck disable=SC1091
    source "${HOME}/miniconda3/etc/profile.d/conda.sh"
    conda activate wm
  fi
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
SEM_MODEL="${SEM_MODEL:-}"
DIPPER_MODEL="${DIPPER_MODEL:-baseline_acl/models/dipper-paraphraser-xxl}"
DIPPER_TOK="${DIPPER_TOK:-baseline_acl/models/t5-v1_1-xxl-tokenizer}"

DATA_DIR="${DATA_DIR:-data/math_distill}"
BL_DATA_DIR="${BL_DATA_DIR:-${DATA_DIR}/baselines}"
CKPT_ROOT="${CKPT_ROOT:-checkpoints/math_distill/gsm8k_05b}"
BL_CKPT_ROOT="${BL_CKPT_ROOT:-${CKPT_ROOT}/baselines}"
BASE_OUT_DIR="${BASE_OUT_DIR:-diagnostics/results/math_distill/gsm8k_05b}"
OUT_DIR="${OUT_DIR:-${BASE_OUT_DIR}/baselines}"

GAMMA="${GAMMA:-0.5}"
DELTA="${DELTA:-3.0}"
HASH_KEY="${HASH_KEY:-15485863}"
SEED="${SEED:-42}"

# Match run_math_distill.sh (math_vanilla_s42 / math_clean_s42) exact SFT budget:
# 7,473 train rows x 2 epochs @ effective batch_size=8, lr=2e-6, constant schedule
EPOCHS="${EPOCHS:-2}"
MICRO_BS="${MICRO_BS:-2}"
SFT_LR="${SFT_LR:-2e-6}"

# Baseline-specific hyperparameters (matching Dolly Table 14/15 exact configs)
LS_EPS="${LS_EPS:-0.1}"
NPO_STEPS="${NPO_STEPS:-200}"
NPO_BETA="${NPO_BETA:-0.1}"
NPO_LR="${NPO_LR:-5e-6}"
B4_ALPHA="${B4_ALPHA:-1.0}"
B4_BATCH="${B4_BATCH:-16}"
SIRA_PCT="${SIRA_PCT:-0.25}"
SIRA_BATCH="${SIRA_BATCH:-8}"
ACL_STRENGTH="${ACL_STRENGTH:-2.5}"

# Optional manual sharding for B4/SIRA (auto-shards across multi-GPU if GPU_ID has commas)
SHARD_ID="${SHARD_ID:-}"
NUM_SHARDS="${NUM_SHARDS:-}"

KGW_TRAIN="${DATA_DIR}/gsm8k_qwen2_5_14b_kgw_gamma${GAMMA}_delta${DELTA}_train.parquet"
KGW_TEST="${DATA_DIR}/gsm8k_qwen2_5_14b_kgw_gamma${GAMMA}_delta${DELTA}_test.parquet"
CLEAN_TEST="${DATA_DIR}/gsm8k_qwen2_5_14b_clean_test.parquet"
VANILLA_CKPT="${VANILLA_CKPT:-${CKPT_ROOT}/math_vanilla_s42/hf_model}"
AUTO_TRAIN_VANILLA="${AUTO_TRAIN_VANILLA:-0}"

ACL_RULES="${BL_DATA_DIR}/acl_rules_gsm8k_n1_s${SEED}.json"
B4_PARQUET="${BL_DATA_DIR}/gsm8k_kgw_b4_a${B4_ALPHA}_train.parquet"
SIRA_PARQUET="${BL_DATA_DIR}/gsm8k_kgw_sira_p25_train.parquet"
UP_PARQUET="${BL_DATA_DIR}/gsm8k_kgw_up_dipper_train.parquet"
TP_PARQUET="${BL_DATA_DIR}/gsm8k_kgw_tp_s${ACL_STRENGTH}_train.parquet"

STAGES="${STAGES:-prep train eval_math eval_wm summary}"
METHODS_RAW="${METHODS:-all}"
case "${METHODS_RAW}" in
  all)     METHODS="prune10 prune20 ls npo wn b4 sira up tp" ;;
  fast)    METHODS="prune10 prune20 ls npo wn" ;;
  rewrite) METHODS="b4 sira up tp" ;;
  *)       METHODS="${METHODS_RAW}" ;;
esac

DRY_RUN="${DRY_RUN:-0}"
OVERWRITE="${OVERWRITE:-0}"
OOM_MAX_RETRIES="${OOM_MAX_RETRIES:-60}"
OOM_WAIT_SEC="${OOM_WAIT_SEC:-90}"
VRAM_POLL_SEC="${VRAM_POLL_SEC:-60}"
DISABLE_VRAM_GUARD="${DISABLE_VRAM_GUARD:-0}"

# Auto-adapt vLLM memory utilization to 40G vs 80G GPU
GPU_TOTAL_MB="$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits -i "${PRIMARY_GPU}" 2>/dev/null | head -n1 | tr -d '[:space:]' || true)"
if [ -n "${GPU_TOTAL_MB}" ] && [ "${GPU_TOTAL_MB}" -ge 60000 ] 2>/dev/null; then
  EVAL_GPU_UTIL="${EVAL_GPU_UTIL:-0.20}"
  EVAL_MIN_GB="${EVAL_MIN_GB:-17}"
else
  EVAL_GPU_UTIL="${EVAL_GPU_UTIL:-0.35}"
  EVAL_MIN_GB="${EVAL_MIN_GB:-15}"
fi

mkdir -p "${BL_DATA_DIR}" "${BL_CKPT_ROOT}" "${OUT_DIR}"
if [ "${DRY_RUN}" != "1" ]; then
  LOG_FILE="${OUT_DIR}/run_table17_baselines.log"
  exec > >(tee -a "${LOG_FILE}") 2>&1
fi

echo "============================================================================"
echo "[Table 17 — GSM8K Math CoT Baselines] Started $(date -Iseconds 2>/dev/null || date)"
echo "  GPU_ID=${GPU_ID} (primary=${PRIMARY_GPU}) | DRY_RUN=${DRY_RUN}"
echo "  METHODS=${METHODS}"
echo "  STAGES=${STAGES}"
echo "  KGW_TRAIN=${KGW_TRAIN}"
echo "  VANILLA_CKPT=${VANILLA_CKPT}"
echo "  SFT_LR=${SFT_LR} | EPOCHS=${EPOCHS} | SEED=${SEED}"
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

run_cmd() {
  if [ "${DRY_RUN}" = "1" ]; then
    echo "[DRY-RUN] $*"
    return 0
  fi
  "$@"
}

run_gpu_guarded() {
  local gpus="$1"
  local min_gb="$2"
  shift 2
  local guard_flags=(
    --gpus "${gpus}"
    --min-total-gb "${min_gb}"
    --max-retries "${OOM_MAX_RETRIES}"
    --wait-sec "${OOM_WAIT_SEC}"
    --poll-sec "${VRAM_POLL_SEC}"
  )
  if [ "${DISABLE_VRAM_GUARD}" = "1" ]; then
    guard_flags+=(--no-vram-wait)
  fi
  run_cmd python diagnostics/utility_audit/gpu_guard.py "${guard_flags[@]}" -- "$@"
}

model_name_for() {
  case "$1" in
    prune10) echo "bl_prune10_s${SEED}" ;;
    prune20) echo "bl_prune20_s${SEED}" ;;
    ls)      echo "bl_ls_eps${LS_EPS}_s${SEED}" ;;
    npo)     echo "bl_npo_s${NPO_STEPS}_b${NPO_BETA}_s${SEED}" ;;
    wn)      echo "bl_wn_s${ACL_STRENGTH}_s${SEED}" ;;
    b4)      echo "bl_b4_a${B4_ALPHA}_s${SEED}" ;;
    sira)    echo "bl_sira_p25_s${SEED}" ;;
    up)      echo "bl_up_dipper_s${SEED}" ;;
    tp)      echo "bl_tp_s${ACL_STRENGTH}_s${SEED}" ;;
    *)       echo "[ERROR] Unknown method: $1" >&2; exit 1 ;;
  esac
}

model_ckpt_for() {
  local m="$1"
  if [ "${m}" = "wn" ]; then
    echo "${VANILLA_CKPT}"
  else
    echo "${BL_CKPT_ROOT}/$(model_name_for "${m}")/hf_model"
  fi
}

ensure_vanilla_ckpt() {
  if [ "${DRY_RUN}" = "1" ]; then
    return 0
  fi
  if [ -f "${VANILLA_CKPT}/config.json" ]; then
    return 0
  fi
  if [ "${AUTO_TRAIN_VANILLA}" = "1" ]; then
    echo "--- [AUTO-TRAIN] Missing ${VANILLA_CKPT}; training math_vanilla_s42 first ---"
    run_gpu_guarded "${PRIMARY_GPU}" 12 python warmup_debias/01_vanilla_sft_ctrl/train.py \
      --model-path "${STUDENT_MODEL}" \
      --train-file "${KGW_TRAIN}" \
      --output-dir "$(dirname "${VANILLA_CKPT}")" \
      --epochs "${EPOCHS}" \
      --batch-size 8 \
      --micro-batch-size "${MICRO_BS}" \
      --lr "${SFT_LR}" \
      --weight-decay 0.01 \
      --grad-clip 0.2 \
      --warmup-ratio 0.03 \
      --lr-schedule constant \
      --seed "${SEED}"
  else
    echo "[ERROR] Required Watermark-SFT (n=1) checkpoint not found: ${VANILLA_CKPT}" >&2
    echo "        Set VANILLA_CKPT=/path/to/hf_model or AUTO_TRAIN_VANILLA=1." >&2
    exit 1
  fi
}

ensure_acl_rules() {
  if [ -f "${ACL_RULES}" ] && [ "${OVERWRITE}" != "1" ]; then
    echo "--- [RULES SKIP] ${ACL_RULES} exists ---"
    return 0
  fi
  ensure_vanilla_ckpt
  if [ "${OVERWRITE}" = "1" ] && [ -f "${ACL_RULES}" ]; then
    run_cmd rm -f "${ACL_RULES}"
  fi
  echo "--- [PREP ACL RULES] Extracting GSM8K n=1 watermark rules -> ${ACL_RULES} ---"
  run_gpu_guarded "${PRIMARY_GPU}" 10 python baseline_acl/steal_watermark.py \
    --input "${KGW_TRAIN}" \
    --model-before "${STUDENT_MODEL}" \
    --model-after "${VANILLA_CKPT}" \
    --output "${ACL_RULES}" \
    --device cuda \
    --dtype auto
}

train_standard_sft() {
  local m="$1"
  local train_pq="$2"
  local mname
  mname="$(model_name_for "${m}")"
  local run_dir="${BL_CKPT_ROOT}/${mname}"
  if [ -f "${run_dir}/hf_model/config.json" ] && [ "${OVERWRITE}" != "1" ]; then
    echo "--- [TRAIN SKIP] ${mname} ---"
    return 0
  fi
  echo "--- [TRAIN SFT (${m})] ${mname} on ${train_pq} ---"
  run_gpu_guarded "${PRIMARY_GPU}" 12 python warmup_debias/01_vanilla_sft_ctrl/train.py \
    --model-path "${STUDENT_MODEL}" \
    --train-file "${train_pq}" \
    --output-dir "${run_dir}" \
    --epochs "${EPOCHS}" \
    --batch-size 8 \
    --micro-batch-size "${MICRO_BS}" \
    --lr "${SFT_LR}" \
    --weight-decay 0.01 \
    --grad-clip 0.2 \
    --warmup-ratio 0.03 \
    --lr-schedule constant \
    --seed "${SEED}"
}

run_sharded_scrub() {
  local script="$1"
  shift 1
  IFS=',' read -r -a GPU_ARR <<< "${GPU_ID}"
  local n_gpus="${#GPU_ARR[@]}"

  if [ -n "${NUM_SHARDS}" ] && [ -n "${SHARD_ID}" ]; then
    run_gpu_guarded "${PRIMARY_GPU}" 16 python "${script}" "$@" --shard-id "${SHARD_ID}" --num-shards "${NUM_SHARDS}"
  elif [ "${n_gpus}" -gt 1 ]; then
    echo "--- [SHARDED] Launching ${n_gpus} parallel shards across GPUs (${GPU_ID}) ---"
    local pids=()
    for idx in "${!GPU_ARR[@]}"; do
      run_gpu_guarded "${GPU_ARR[$idx]}" 16 python "${script}" "$@" --shard-id "${idx}" --num-shards "${n_gpus}" &
      pids+=("$!")
    done
    for pid in "${pids[@]}"; do
      wait "${pid}"
    done
  else
    run_gpu_guarded "${PRIMARY_GPU}" 16 python "${script}" "$@"
  fi
}

# ------------------------------------------------------------------------------
# Stage 1: Prepare (Rule extraction for WN/TP; data rewriting for B4/SIRA/UP/TP)
# ------------------------------------------------------------------------------
if has_stage "prep"; then
  echo "=== [Stage 1/5] Preparing Baseline Data & Rules ==="
  for m in ${METHODS}; do
    case "${m}" in
      wn)
        ensure_acl_rules
        ;;
      tp)
        ensure_acl_rules
        if [ -f "${TP_PARQUET}" ] && [ "${OVERWRITE}" != "1" ]; then
          echo "--- [PREP SKIP] ${TP_PARQUET} exists ---"
        else
          IFS=',' read -r -a GPU_ARR <<< "${GPU_ID}"
          echo "--- [PREP TP] Targeted paraphrasing -> ${TP_PARQUET} (GPUs=${GPU_ID}) ---"
          TP_RESUME_FLAG=()
          if [ -f "${TP_PARQUET}.progress.jsonl" ] && [ "${OVERWRITE}" != "1" ]; then
            TP_RESUME_FLAG=(--resume)
          fi
          run_gpu_guarded "${GPU_ID}" "$((12 * ${#GPU_ARR[@]}))" python baseline_acl/paraphrase_tp.py \
            --input "${KGW_TRAIN}" \
            --output "${TP_PARQUET}" \
            --rules "${ACL_RULES}" \
            --model "${STUDENT_MODEL}" \
            --inverse-strength "${ACL_STRENGTH}" \
            --generation-policy efficient-v1 \
            --on-failure keep-last \
            --num-gpus "${#GPU_ARR[@]}" \
            --dtype auto \
            --seed "${SEED}" \
            ${TP_RESUME_FLAG[@]+"${TP_RESUME_FLAG[@]}"}
        fi
        ;;
      up)
        if [ -f "${UP_PARQUET}" ] && [ "${OVERWRITE}" != "1" ]; then
          echo "--- [PREP SKIP] ${UP_PARQUET} exists ---"
        else
          IFS=',' read -r -a GPU_ARR <<< "${GPU_ID}"
          echo "--- [PREP UP (DIPPER)] Paraphrasing -> ${UP_PARQUET} (GPUs=${GPU_ID}) ---"
          run_gpu_guarded "${GPU_ID}" "$((30 * ${#GPU_ARR[@]}))" python baseline_acl/paraphrase_up.py \
            --input "${KGW_TRAIN}" \
            --output "${UP_PARQUET}" \
            --model "${DIPPER_MODEL}" \
            --tokenizer "${DIPPER_TOK}" \
            --num-gpus "${#GPU_ARR[@]}" \
            --dtype auto \
            --on-failure keep-original \
            --seed "${SEED}"
        fi
        ;;
      b4)
        if [ -f "${B4_PARQUET}" ] && [ "${OVERWRITE}" != "1" ]; then
          echo "--- [PREP SKIP] ${B4_PARQUET} exists ---"
        else
          ensure_vanilla_ckpt
          SEM_ARGS=()
          if [ -n "${SEM_MODEL}" ]; then
            SEM_ARGS=(--sem-model "${SEM_MODEL}")
          fi
          echo "--- [PREP B4] Black-box proxy scrubbing -> ${B4_PARQUET} ---"
          run_sharded_scrub baselines/b4/scrub_b4.py \
            --input "${KGW_TRAIN}" \
            --output "${B4_PARQUET}" \
            --wm-proxy "${VANILLA_CKPT}" \
            --base-proxy "${STUDENT_MODEL}" \
            --alpha "${B4_ALPHA}" \
            --batch-size "${B4_BATCH}" \
            --seed "${SEED}" \
            ${SEM_ARGS[@]+"${SEM_ARGS[@]}"}
        fi
        ;;
      sira)
        if [ -f "${SIRA_PARQUET}" ] && [ "${OVERWRITE}" != "1" ]; then
          echo "--- [PREP SKIP] ${SIRA_PARQUET} exists ---"
        else
          REWRITE_ARGS=()
          if [ -n "${SEM_MODEL}" ]; then
            REWRITE_ARGS=(--rewrite-model "${SEM_MODEL}")
          fi
          echo "--- [PREP SIRA] Self-information top-25% rewrite -> ${SIRA_PARQUET} ---"
          run_sharded_scrub baselines/sira/scrub_sira.py \
            --input "${KGW_TRAIN}" \
            --output "${SIRA_PARQUET}" \
            --ref-model "${STUDENT_MODEL}" \
            --surprisal-percentile "${SIRA_PCT}" \
            --batch-size "${SIRA_BATCH}" \
            --seed "${SEED}" \
            ${REWRITE_ARGS[@]+"${REWRITE_ARGS[@]}"}
        fi
        ;;
      prune10|prune20|ls|npo)
        ;;
    esac
  done
fi

# ------------------------------------------------------------------------------
# Stage 2: Train / Construct Student Checkpoints
# ------------------------------------------------------------------------------
if has_stage "train"; then
  echo "=== [Stage 2/5] Training / Building Baseline Checkpoints ==="
  for m in ${METHODS}; do
    MNAME="$(model_name_for "${m}")"
    RUN_DIR="${BL_CKPT_ROOT}/${MNAME}"
    case "${m}" in
      prune10|prune20)
        RATIO="$( [ "${m}" = "prune10" ] && echo "0.10" || echo "0.20" )"
        if [ -f "${RUN_DIR}/hf_model/config.json" ] && [ "${OVERWRITE}" != "1" ]; then
          echo "--- [PRUNE SKIP] ${MNAME} ---"
        else
          ensure_vanilla_ckpt
          echo "--- [PRUNE ${RATIO}] ${MNAME} from ${VANILLA_CKPT} ---"
          run_cmd python baselines/unstructured_pruning/prune.py \
            --warmup-model "${VANILLA_CKPT}" \
            --output-dir "${RUN_DIR}" \
            --prune-ratio "${RATIO}" \
            --scope layer
        fi
        ;;
      ls)
        if [ -f "${RUN_DIR}/hf_model/config.json" ] && [ "${OVERWRITE}" != "1" ]; then
          echo "--- [TRAIN SKIP] ${MNAME} ---"
        else
          echo "--- [TRAIN Label Smoothing eps=${LS_EPS}] ${MNAME} ---"
          run_gpu_guarded "${PRIMARY_GPU}" 12 python baselines/label_smoothing/train.py \
            --model-path "${STUDENT_MODEL}" \
            --train-file "${KGW_TRAIN}" \
            --output-dir "${RUN_DIR}" \
            --label-smoothing "${LS_EPS}" \
            --epochs "${EPOCHS}" \
            --batch-size 8 \
            --micro-batch-size "${MICRO_BS}" \
            --lr "${SFT_LR}" \
            --weight-decay 0.01 \
            --grad-clip 0.2 \
            --warmup-ratio 0.03 \
            --lr-schedule constant \
            --seed "${SEED}"
        fi
        ;;
      npo)
        if [ -f "${RUN_DIR}/hf_model/config.json" ] && [ "${OVERWRITE}" != "1" ]; then
          echo "--- [TRAIN SKIP] ${MNAME} ---"
        else
          ensure_vanilla_ckpt
          echo "--- [TRAIN NPO steps=${NPO_STEPS}, beta=${NPO_BETA}] ${MNAME} ---"
          run_gpu_guarded "${PRIMARY_GPU}" 12 python baselines/npo/train.py \
            --warmup-model "${VANILLA_CKPT}" \
            --forget-file "${KGW_TRAIN}" \
            --output-dir "${RUN_DIR}" \
            --max-steps "${NPO_STEPS}" \
            --beta "${NPO_BETA}" \
            --batch-size 8 \
            --micro-batch-size "${MICRO_BS}" \
            --lr "${NPO_LR}" \
            --seed "${SEED}"
        fi
        ;;
      wn)
        echo "--- [TRAIN SKIP] WN is an inference-time patch (reuses ${VANILLA_CKPT}) ---"
        ;;
      b4)   train_standard_sft b4   "${B4_PARQUET}" ;;
      sira) train_standard_sft sira "${SIRA_PARQUET}" ;;
      up)   train_standard_sft up   "${UP_PARQUET}" ;;
      tp)   train_standard_sft tp   "${TP_PARQUET}" ;;
    esac
  done
fi

# ------------------------------------------------------------------------------
# Stage 3: 5-Shot Math Reasoning Evaluation (Completion + Chat)
# ------------------------------------------------------------------------------
if has_stage "eval_math"; then
  echo "=== [Stage 3/5] 5-Shot Math Evaluation (Completion + Chat) ==="
  for m in ${METHODS}; do
    MNAME="$(model_name_for "${m}")"
    CKPT="$(model_ckpt_for "${m}")"
    if [ "${DRY_RUN}" != "1" ] && [ ! -f "${CKPT}/config.json" ]; then
      echo "[WARN] Skipping missing checkpoint in eval_math: ${MNAME} -> ${CKPT}"
      continue
    fi
    WN_ARGS=()
    if [ "${m}" = "wn" ]; then
      WN_ARGS=(--wn-rules "${ACL_RULES}" --wn-strength "${ACL_STRENGTH}")
    fi

    if [ ! -f "${OUT_DIR}/eval_5shot/${MNAME}/math_5shot_metrics.json" ] || [ "${OVERWRITE}" = "1" ]; then
      echo "--- [5-Shot Completion] ${MNAME} ---"
      run_gpu_guarded "${PRIMARY_GPU}" "${EVAL_MIN_GB}" python diagnostics/math_distill/eval_math_5shot.py \
        --model-name "${MNAME}" \
        --model-path "${CKPT}" \
        --data-dir "${DATA_DIR}" \
        --out-dir "${OUT_DIR}/eval_5shot" \
        --benchmarks gsm8k svamp math500 \
        --prompt-mode completion \
        --gpu-memory-utilization "${EVAL_GPU_UTIL}" \
        ${WN_ARGS[@]+"${WN_ARGS[@]}"}
    else
      echo "--- [5-Shot Completion SKIP] ${MNAME} ---"
    fi

    if [ ! -f "${OUT_DIR}/eval_chat/${MNAME}/math_5shot_metrics.json" ] || [ "${OVERWRITE}" = "1" ]; then
      echo "--- [5-Shot Chat] ${MNAME} ---"
      run_gpu_guarded "${PRIMARY_GPU}" "${EVAL_MIN_GB}" python diagnostics/math_distill/eval_math_5shot.py \
        --model-name "${MNAME}" \
        --model-path "${CKPT}" \
        --data-dir "${DATA_DIR}" \
        --out-dir "${OUT_DIR}/eval_chat" \
        --benchmarks gsm8k svamp \
        --prompt-mode chat \
        --gpu-memory-utilization "${EVAL_GPU_UTIL}" \
        ${WN_ARGS[@]+"${WN_ARGS[@]}"}
    else
      echo "--- [5-Shot Chat SKIP] ${MNAME} ---"
    fi
  done
fi

# ------------------------------------------------------------------------------
# Stage 4: Single-Model Watermark Radioactivity & Fluency Audit (KGW n=1)
# ------------------------------------------------------------------------------
if has_stage "eval_wm"; then
  echo "=== [Stage 4/5] Watermark Radioactivity Audit (KGW n=1, Single 0.5B) ==="
  for m in ${METHODS}; do
    MNAME="$(model_name_for "${m}")"
    CKPT="$(model_ckpt_for "${m}")"
    if [ "${DRY_RUN}" != "1" ] && [ ! -f "${CKPT}/config.json" ]; then
      echo "[WARN] Skipping missing checkpoint in eval_wm: ${MNAME} -> ${CKPT}"
      continue
    fi
    if [ -f "${OUT_DIR}/wm_audit/${MNAME}/ngram_eval_record.json" ] && [ "${OVERWRITE}" != "1" ]; then
      echo "--- [WM Audit SKIP] ${MNAME} ---"
      continue
    fi
    WN_ARGS=()
    if [ "${m}" = "wn" ]; then
      WN_ARGS=(--wn-rules "${ACL_RULES}" --wn-strength "${ACL_STRENGTH}")
    fi
    echo "--- [WM Audit] ${MNAME} ---"
    run_gpu_guarded "${PRIMARY_GPU}" "${EVAL_MIN_GB}" python warmup_debias/11_matched_distillation/eval_ngram_radioactivity.py \
      --model-name "${MNAME}" \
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
      --seed "${SEED}" \
      ${WN_ARGS[@]+"${WN_ARGS[@]}"}
  done
fi

# ------------------------------------------------------------------------------
# Stage 5: Render Table 17 Summary (Markdown + JSON + Ready-to-Paste LaTeX)
# ------------------------------------------------------------------------------
if has_stage "summary"; then
  echo "=== [Stage 5/5] Rendering Table 17 Summary & LaTeX Rows ==="
  run_cmd python diagnostics/math_distill/summarize_table17_baselines.py \
    --base-out-dir "${BASE_OUT_DIR}" \
    --baselines-out-dir "${OUT_DIR}"
fi

echo "============================================================================"
echo "[Table 17 — GSM8K Baselines] Finished $(date -Iseconds 2>/dev/null || date)"
echo "  Summary : ${OUT_DIR}/TABLE17_MATH_BASELINES_SUMMARY.md"
echo "  LaTeX   : ${OUT_DIR}/table17_latex_rows.tex"
echo "============================================================================"
