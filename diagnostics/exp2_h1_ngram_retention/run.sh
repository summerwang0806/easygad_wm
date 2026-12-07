#!/usr/bin/env bash
# ==============================================================================
# Experiment H1 (Full Runner): Retention Stats, Greenlist Breakdown,
#                              Gradient Projection, & Stratified Distillation
# ==============================================================================
# Steps:
#   1. Compute (prev n-gram, token) retention rates (n=1,2,3) and evaluation-only
#      KGW greenlist hit rates (Retained pairs vs Modified pairs) for UP(DIPPER) & TP.
#   2. Stratify UP(DIPPER) strictly by key-free n=1 retention into Low / Mid / High
#      equal-size tertiles (+ matched-size Clean-UP subsample if available).
#   3. Run gradient projection diagnostic (-<g, u_wm>, -<g, u_task>) on each stratum.
#   4. Distill canonical seed 42 on Low / Mid / High (+ matched Clean-UP control)
#      with identical fp32 SFT hyperparams, evaluate all 3 detectors + quality,
#      and summarize monotonicity in diagnostics/results/exp_h1/exp_h1_summary.{json,md}.
#
# Usage:
#   CUDA_VISIBLE_DEVICES=0 bash diagnostics/exp2_h1_ngram_retention/run.sh
# Optional env overrides:
#   SEEDS="42" (or "42 43 44") RUN_STRATIFIED_TRAIN=1 RUN_GRAD_DIAG=1
#   STRATA_EPOCHS=1 (all tertiles have identical sample count N/3 -> identical steps)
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
STRATA_DIR="${STRATA_DIR:-diagnostics/data/h1_strata}"
CKPT_ROOT="${CKPT_ROOT:-diagnostics/checkpoints/exp_h1}"
OUT_DIR="${OUT_DIR:-diagnostics/results/exp_h1}"
SEEDS="${SEEDS:-42}"
RUN_RETENTION="${RUN_RETENTION:-1}"
RUN_GRAD_DIAG="${RUN_GRAD_DIAG:-1}"
RUN_STRATIFIED_TRAIN="${RUN_STRATIFIED_TRAIN:-1}"
STRATA_EPOCHS="${STRATA_EPOCHS:-1}"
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
TP_KGW="data/tp_warmup_dolly15k_qwen2_5_14b_kgw_gamma0.5_delta3_student_newtrain_strength2.5.parquet"
CLEAN_UP="diagnostics/data/h3_clean_up_dipper_train.parquet"

mkdir -p "${STRATA_DIR}" "${CKPT_ROOT}" "${OUT_DIR}"
LOG_FILE="${OUT_DIR}/run.log"
exec > >(tee -a "${LOG_FILE}") 2>&1

echo "=== [Exp H1] Started $(date -Iseconds) | GPU=${CUDA_VISIBLE_DEVICES:-<all>} ==="

if [ "${RUN_RETENTION}" = "1" ]; then
  echo "--- [H1.1] Retention stats (n=1,2,3), KGW greenlist breakdown & UP tertile stratification ---"
  CLEAN_ARG=()
  if [ -f "${CLEAN_UP}" ]; then
    CLEAN_ARG=(--clean-control-parquet "${CLEAN_UP}")
  fi
  python diagnostics/exp2_h1_ngram_retention/analyze_retention.py \
    --orig-parquet "${ORIG_KGW}" \
    --targets "up_dipper=${UP_KGW}" "tp_student=${TP_KGW}" \
    --stratify-tag up_dipper \
    --strata-out-dir "${STRATA_DIR}" \
    --seed 42 \
    --out-dir "${OUT_DIR}" \
    "${CLEAN_ARG[@]}"
else
  echo "[SKIP H1.1] RUN_RETENTION=0 (reusing existing strata in ${STRATA_DIR})"
fi

if [ "${RUN_GRAD_DIAG}" = "1" ]; then
  echo "--- [H1.2] Gradient projection diagnostic along homologous u_wm & u_task ---"
  GRAD_STRATA=(
    "up_low=${STRATA_DIR}/up_dipper_low_train.parquet"
    "up_mid=${STRATA_DIR}/up_dipper_mid_train.parquet"
    "up_high=${STRATA_DIR}/up_dipper_high_train.parquet"
  )
  CLEAN_SUB="$(find "${STRATA_DIR}" -maxdepth 1 -name 'clean_control_sub*_train.parquet' | head -n 1 || true)"
  [ -n "${CLEAN_SUB}" ] && GRAD_STRATA+=("clean_up_sub=${CLEAN_SUB}")
  python diagnostics/exp2_h1_ngram_retention/grad_projection_diag.py \
    --strata "${GRAD_STRATA[@]}" \
    --ref-model-name wd_d3f_01_vanilla \
    --task-ctrl-name clean_warmup_control \
    --batch-size 8 \
    --num-batches 64 \
    --seed 42 \
    --out-dir "${OUT_DIR}"
fi

if [ "${RUN_STRATIFIED_TRAIN}" = "1" ]; then
  echo "--- [H1.3] Stratified distillation across Low / Mid / High retention tertiles (${SEEDS}) ---"
  declare -A STRAT_MAP=(
    ["h1_up_low"]="${STRATA_DIR}/up_dipper_low_train.parquet"
    ["h1_up_mid"]="${STRATA_DIR}/up_dipper_mid_train.parquet"
    ["h1_up_high"]="${STRATA_DIR}/up_dipper_high_train.parquet"
  )
  ORDER=("h1_up_low" "h1_up_mid" "h1_up_high")
  CLEAN_SUB="$(find "${STRATA_DIR}" -maxdepth 1 -name 'clean_control_sub*_train.parquet' | head -n 1 || true)"
  if [ -n "${CLEAN_SUB}" ]; then
    STRAT_MAP["h1_clean_up_sub"]="${CLEAN_SUB}"
    ORDER=("h1_clean_up_sub" "${ORDER[@]}")
  fi

  for GRP in "${ORDER[@]}"; do
    DATA_FILE="${STRAT_MAP[${GRP}]}"
    for SEED in ${SEEDS}; do
      MODEL_NAME="${GRP}_s${SEED}"
      RUN_DIR="${CKPT_ROOT}/${MODEL_NAME}"
      HF_DIR="${RUN_DIR}/hf_model"

      if [ ! -f "${HF_DIR}/config.json" ]; then
        echo "--- [H1 Train] ${MODEL_NAME} (data=${DATA_FILE}, epochs=${STRATA_EPOCHS}, seed=${SEED}) ---"
        python warmup_debias/01_vanilla_sft_ctrl/train.py \
          --train-file "${DATA_FILE}" \
          --output-dir "${RUN_DIR}" \
          --epochs "${STRATA_EPOCHS}" \
          --batch-size 8 \
          --micro-batch-size "${MICRO_BS}" \
          --lr 1e-6 \
          --weight-decay 0.01 \
          --grad-clip 0.2 \
          --warmup-ratio 0.03 \
          --lr-schedule constant \
          --seed "${SEED}"
      fi

      echo "--- [H1 Eval] ${MODEL_NAME} ---"
      EXTRA_EVAL=()
      [ "${SKIP_PPL}" = "1" ] && EXTRA_EVAL+=(--skip-ppl)
      python diagnostics/common/eval_suite.py \
        --model-name "${MODEL_NAME}" \
        --model-path "${HF_DIR}" \
        --group "${GRP}" \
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
        "${EXTRA_EVAL[@]}"
    done
  done

  echo "--- [H1 Summarize] ---"
  python diagnostics/common/summarize.py \
    --input-dir "${OUT_DIR}" \
    --out-prefix "${OUT_DIR}/exp_h1_summary" \
    --title "Experiment H1: Stratified Distillation by Local (prev n-gram, token) Retention" \
    --include-refs base_qwen25_05b clean_gad_control \
    --group-order ref:base_qwen25_05b ref:clean_gad_control h1_clean_up_sub h1_up_low h1_up_mid h1_up_high \
    --note "**Retention & Greenlist Breakdown**: see \`${OUT_DIR}/retention_report.md\`." \
    --note "**Gradient Projection Diagnostic**: see \`${OUT_DIR}/grad_projection_diag.md\`." \
    --note "**Seeds**: \`${SEEDS}\` | **Epochs per tertile**: \`${STRATA_EPOCHS}\` (equal sample count across all strata)."
fi

echo "=== [Exp H1] DONE $(date -Iseconds) -> ${OUT_DIR}/ ==="
