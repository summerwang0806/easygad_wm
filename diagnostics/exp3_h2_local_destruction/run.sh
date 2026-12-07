#!/usr/bin/env bash
# ==============================================================================
# Experiment H2 (Full Runner): Destroy Local Structure -> Verify Retention ~0
#                              -> Distill (Seed 42) -> Detectors + Capability
# ==============================================================================
# Applies three key-free local-structure destruction operators on UP(DIPPER) data:
#   1. h2_up_shuffle       : sentence-level bigram-breaking word-order shuffle
#   2. h2_up_synonym       : lexical synonym replacement (wordnet / vllm / openai)
#   3. h2_up_backtranslate : En -> Chinese -> En round-trip translation (vllm / openai)
#
# Then:
#   - Verifies with H1's analyze_retention.py that n=1,2,3 retention drops near 0.
#   - Distills canonical seed 42 (override via SEEDS="42 43 44") on the exact same fp32 SFT stack.
#   - Evaluates all 3 detectors + homologous displacement + Dolly-500 quality +
#     pinned lm_eval (arc_easy,hellaswag,piqa,boolq,lambada_openai; fewshot=0,
#     batch_size=16, seed=42) + OPTIONAL auxiliary GSM8K (H2_INCLUDE_GSM8K=1,
#     explicitly annotated as high-noise auxiliary at 0.5B scale).
#   - Summarizes alongside H3's Clean-UP & KGW-UP controls.
#
# Usage:
#   CUDA_VISIBLE_DEVICES=0 bash diagnostics/exp3_h2_local_destruction/run.sh
# Optional env overrides:
#   SEEDS="42" (or "42 43 44") MODES="shuffle synonym backtranslate"
#   SYNONYM_BACKEND=wordnet (or vllm / openai)
#   BT_BACKEND=vllm (or openai, with OPENAI_API_KEY & OPENAI_BASE_URL)
#   H2_INCLUDE_GSM8K=1 RUN_CLEAN_H2=0
# ==============================================================================
set -euo pipefail
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export VLLM_USE_V1=0

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${REPO_DIR}"

if [ -f "/app/wwx/miniconda3/etc/profile.d/conda.sh" ]; then
  # shellcheck disable=SC1091
  source "/app/wwx/miniconda3/etc/profile.d/conda.sh"
  conda activate wm
fi

WORK_DIR="${WORK_DIR:-wm_basin_work}"
SUSPECTS_SUBDIR="${SUSPECTS_SUBDIR:-suspects_mw100_diag}"
DATA_DIR="${DATA_DIR:-diagnostics/data/h2_destroyed}"
CKPT_ROOT="${CKPT_ROOT:-diagnostics/checkpoints/exp_h2}"
OUT_DIR="${OUT_DIR:-diagnostics/results/exp_h2}"
H3_RESULTS_DIR="${H3_RESULTS_DIR:-diagnostics/results/exp_h3}"

SEEDS="${SEEDS:-42}"
MODES="${MODES:-shuffle synonym backtranslate}"
SYNONYM_BACKEND="${SYNONYM_BACKEND:-wordnet}"
BT_BACKEND="${BT_BACKEND:-vllm}"
PIVOT_LANG="${PIVOT_LANG:-Chinese}"
LLM_MODEL="${LLM_MODEL:-/app/public_models/Qwen2.5-14B-Instruct}"
API_MODEL="${API_MODEL:-gpt-4o-mini}"
H2_INCLUDE_GSM8K="${H2_INCLUDE_GSM8K:-1}"
RUN_CLEAN_H2="${RUN_CLEAN_H2:-0}"

GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.55}"
EVAL_BS="${EVAL_BS:-16}"
GRAD_BS="${GRAD_BS:-6}"
MICRO_BS="${MICRO_BS:-2}"
SKIP_PPL="${SKIP_PPL:-0}"
RADIUS_2D="${RADIUS_2D:-8.422735}"
RADIUS_1D="${RADIUS_1D:-11.230313}"
LMEVAL_FEWSHOT="${LMEVAL_FEWSHOT:-0}"
LMEVAL_BS="${LMEVAL_BS:-16}"
LMEVAL_SEED="${LMEVAL_SEED:-42}"

ORIG_KGW="data/dolly15k_qwen2_5_14b_kgw_gamma0.5_delta3_newtrain.parquet"
UP_KGW="data/dolly15k_qwen2_5_14b_kgw_gamma0.5_delta3_up_dipper_newtrain.parquet"
CLEAN_UP="diagnostics/data/h3_clean_up_dipper_train.parquet"

mkdir -p "${DATA_DIR}" "${CKPT_ROOT}" "${OUT_DIR}"
LOG_FILE="${OUT_DIR}/run.log"
exec > >(tee -a "${LOG_FILE}") 2>&1

echo "=== [Exp H2] Started $(date -Iseconds) | GPU=${CUDA_VISIBLE_DEVICES:-<all>} ==="
echo "  SEEDS=${SEEDS} MODES=${MODES} SYNONYM_BACKEND=${SYNONYM_BACKEND} BT_BACKEND=${BT_BACKEND}"
echo "  H2_INCLUDE_GSM8K=${H2_INCLUDE_GSM8K} LMEVAL=(fewshot=${LMEVAL_FEWSHOT},bsz=${LMEVAL_BS},seed=${LMEVAL_SEED})"

RET_TARGETS=("up_dipper_orig=${UP_KGW}")

for MODE in ${MODES}; do
  OUT_PQ="${DATA_DIR}/h2_up_${MODE}_train.parquet"
  if [ ! -f "${OUT_PQ}" ]; then
    echo "--- [H2.1] Destroying local structure on UP(DIPPER): mode=${MODE} ---"
    python diagnostics/exp3_h2_local_destruction/destroy_local_structure.py \
      --input "${UP_KGW}" \
      --output "${OUT_PQ}" \
      --mode "${MODE}" \
      --seed 42 \
      --synonym-backend "${SYNONYM_BACKEND}" \
      --bt-backend "${BT_BACKEND}" \
      --pivot-lang "${PIVOT_LANG}" \
      --llm-model "${LLM_MODEL}" \
      --api-model "${API_MODEL}"
  else
    echo "[SKIP DATA] Already exists -> ${OUT_PQ}"
  fi
  RET_TARGETS+=("h2_up_${MODE}=${OUT_PQ}")

  if [ "${RUN_CLEAN_H2}" = "1" ] && [ -f "${CLEAN_UP}" ]; then
    CLEAN_OUT_PQ="${DATA_DIR}/h2_clean_up_${MODE}_train.parquet"
    if [ ! -f "${CLEAN_OUT_PQ}" ]; then
      python diagnostics/exp3_h2_local_destruction/destroy_local_structure.py \
        --input "${CLEAN_UP}" \
        --output "${CLEAN_OUT_PQ}" \
        --mode "${MODE}" \
        --seed 42 \
        --synonym-backend "${SYNONYM_BACKEND}" \
        --bt-backend "${BT_BACKEND}" \
        --pivot-lang "${PIVOT_LANG}" \
        --llm-model "${LLM_MODEL}" \
        --api-model "${API_MODEL}"
    fi
  fi
done

echo "--- [H2.2] Verifying n=1,2,3 retention reduction & KGW greenlist breakdown ---"
python diagnostics/exp2_h1_ngram_retention/analyze_retention.py \
  --orig-parquet "${ORIG_KGW}" \
  --targets "${RET_TARGETS[@]}" \
  --seed 42 \
  --out-dir "${OUT_DIR}/retention_check"

echo "--- [H2.3] Distilling & Evaluating 3 seeds per destruction mode ---"
GSM_FLAG=()
SUMM_GSM_FLAG=()
if [ "${H2_INCLUDE_GSM8K}" = "1" ]; then
  GSM_FLAG=(--include-gsm8k)
  SUMM_GSM_FLAG=(--include-gsm8k)
fi

ARMS=()
for MODE in ${MODES}; do
  ARMS+=("h2_up_${MODE}")
  if [ "${RUN_CLEAN_H2}" = "1" ] && [ -f "${DATA_DIR}/h2_clean_up_${MODE}_train.parquet" ]; then
    ARMS+=("h2_clean_up_${MODE}")
  fi
done

for ARM in "${ARMS[@]}"; do
  DATA_FILE="${DATA_DIR}/${ARM}_train.parquet"
  for SEED in ${SEEDS}; do
    MODEL_NAME="${ARM}_s${SEED}"
    RUN_DIR="${CKPT_ROOT}/${MODEL_NAME}"
    HF_DIR="${RUN_DIR}/hf_model"

    if [ ! -f "${HF_DIR}/config.json" ]; then
      echo "--- [H2 Train] ${MODEL_NAME} (data=${DATA_FILE}, seed=${SEED}) ---"
      python warmup_debias/01_vanilla_sft_ctrl/train.py \
        --train-file "${DATA_FILE}" \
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

    echo "--- [H2 Eval] ${MODEL_NAME} ---"
    EXTRA_EVAL=()
    [ "${SKIP_PPL}" = "1" ] && EXTRA_EVAL+=(--skip-ppl)
    python diagnostics/common/eval_suite.py \
      --model-name "${MODEL_NAME}" \
      --model-path "${HF_DIR}" \
      --group "${ARM}" \
      --seed "${SEED}" \
      --work-dir "${WORK_DIR}" \
      --suspects-subdir "${SUSPECTS_SUBDIR}" \
      --out-dir "${OUT_DIR}" \
      --ref-model-name wd_d3f_01_vanilla \
      --task-ctrl-name clean_warmup_control \
      --radius-2d "${RADIUS_2D}" \
      --radius-1d "${RADIUS_1D}" \
      --gpu-memory-utilization "${GPU_MEM_UTIL}" \
      --eval-batch-size "${EVAL_BS}" \
      --grad-batch-size "${GRAD_BS}" \
      --lmeval-fewshot "${LMEVAL_FEWSHOT}" \
      --lmeval-batch-size "${LMEVAL_BS}" \
      --lmeval-seed "${LMEVAL_SEED}" \
      --run-all-detectors \
      --run-displacement \
      --run-dolly-quality \
      --run-lmeval \
      "${GSM_FLAG[@]}" \
      "${EXTRA_EVAL[@]}"
  done
done

echo "--- [H2 Summarize] Comparing against H3 Clean-UP & KGW-UP controls ---"
python diagnostics/common/summarize.py \
  --input-dir "${OUT_DIR}" \
  --extra-input-dirs "${H3_RESULTS_DIR}" \
  --extra-groups h3_clean_up h3_kgw_up \
  --out-prefix "${OUT_DIR}/exp_h2_summary" \
  --title "Experiment H2: Local-Structure Destruction vs H3 Clean-UP Control (Detectors + Capability)" \
  --include-refs base_qwen25_05b clean_gad_control \
  --group-order ref:base_qwen25_05b ref:clean_gad_control h3_clean_up h3_kgw_up h2_up_shuffle h2_up_synonym h2_up_backtranslate \
  --note "**Post-Destruction Retention Verification**: see \`${OUT_DIR}/retention_check/retention_report.md\`." \
  --note "**Capability Guardrail**: Dolly-500 (ROUGE-L vs 14B/Human, Seq-Rep-3, Llama-3-8B PPL) + \`lm_eval\` (ARC-Easy/HellaSwag/PIQA/BoolQ/LAMBADA); GSM8K is auxiliary only (high variance at 0.5B scale)." \
  "${SUMM_GSM_FLAG[@]}"

echo "=== [Exp H2] DONE $(date -Iseconds) -> ${OUT_DIR}/exp_h2_summary.md ==="
