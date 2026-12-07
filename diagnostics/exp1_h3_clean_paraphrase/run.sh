#!/usr/bin/env bash
# ==============================================================================
# Experiment H3 (Full Runner): Clean-UP vs KGW-UP & Clean-TP vs KGW-TP (Seed 42)
# ==============================================================================
# All arms use the EXACT same fp32 Warmup SFT training stack, data size, and
# hyperparameters (`warmup_debias/01_vanilla_sft_ctrl/train.py`: lr=1e-6, bsz=8,
# micro_bsz=2, 1 epoch, grad_clip=0.2, constant LR after 3% warmup).
#
# Default arms (single canonical seed = 42; override via SEEDS="42 43 44" anytime):
#   - h3_clean_up      : diagnostics/data/h3_clean_up_dipper_train.parquet
#   - h3_kgw_up        : data/dolly15k_qwen2_5_14b_kgw_gamma0.5_delta3_up_dipper_newtrain.parquet
#   - h3_clean_tp      : diagnostics/data/h3_clean_tp_student_train.parquet
#   - h3_kgw_tp        : data/tp_warmup_dolly15k_qwen2_5_14b_kgw_gamma0.5_delta3_student_newtrain_strength2.5.parquet
# Optional homologous unparaphrased anchors (RUN_ANCHORS=1):
#   - h3_clean_vanilla : data/dolly15k_qwen2_5_14b_clean_train.parquet
#   - h3_kgw_vanilla   : data/dolly15k_qwen2_5_14b_kgw_gamma0.5_delta3_newtrain.parquet
#
# Usage:
#   CUDA_VISIBLE_DEVICES=0 bash diagnostics/exp1_h3_clean_paraphrase/run.sh
# Optional env overrides:
#   SEEDS="42" (or "42 43 44") ARMS="h3_clean_up h3_kgw_up h3_clean_tp h3_kgw_tp"
#   RUN_PARAPHRASE=1 RUN_ANCHORS=1 RUN_BASIN_SCAN=0 SKIP_TRAIN=0 SKIP_EVAL=0
#   RADIUS_2D=8.422735 RADIUS_1D=11.230313 LMEVAL_FEWSHOT=0 LMEVAL_BS=16 LMEVAL_SEED=42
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
CKPT_ROOT="${CKPT_ROOT:-diagnostics/checkpoints/exp_h3}"
OUT_DIR="${OUT_DIR:-diagnostics/results/exp_h3}"
SEEDS="${SEEDS:-42}"
RUN_PARAPHRASE="${RUN_PARAPHRASE:-1}"
RUN_ANCHORS="${RUN_ANCHORS:-0}"
RUN_BASIN_SCAN="${RUN_BASIN_SCAN:-0}"
SKIP_TRAIN="${SKIP_TRAIN:-0}"
SKIP_EVAL="${SKIP_EVAL:-0}"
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
MAX_SAMPLES="${MAX_SAMPLES:-}"

mkdir -p "${CKPT_ROOT}" "${OUT_DIR}"
LOG_FILE="${OUT_DIR}/run.log"
exec > >(tee -a "${LOG_FILE}") 2>&1

echo "=== [Exp H3] Started $(date -Iseconds) | GPU=${CUDA_VISIBLE_DEVICES:-<all>} ==="
echo "  SEEDS=${SEEDS} RUN_PARAPHRASE=${RUN_PARAPHRASE} RUN_ANCHORS=${RUN_ANCHORS}"
echo "  RADIUS_2D=${RADIUS_2D} RADIUS_1D=${RADIUS_1D} LMEVAL=(fewshot=${LMEVAL_FEWSHOT},bsz=${LMEVAL_BS},seed=${LMEVAL_SEED})"

if [ "${RUN_PARAPHRASE}" = "1" ]; then
  bash "${SCRIPT_DIR}/run_paraphrase.sh"
fi

declare -A ARM_DATA=(
  ["h3_clean_up"]="diagnostics/data/h3_clean_up_dipper_train.parquet"
  ["h3_kgw_up"]="data/dolly15k_qwen2_5_14b_kgw_gamma0.5_delta3_up_dipper_newtrain.parquet"
  ["h3_clean_tp"]="diagnostics/data/h3_clean_tp_student_train.parquet"
  ["h3_kgw_tp"]="data/tp_warmup_dolly15k_qwen2_5_14b_kgw_gamma0.5_delta3_student_newtrain_strength2.5.parquet"
  ["h3_clean_vanilla"]="data/dolly15k_qwen2_5_14b_clean_train.parquet"
  ["h3_kgw_vanilla"]="data/dolly15k_qwen2_5_14b_kgw_gamma0.5_delta3_newtrain.parquet"
)

if [ -z "${ARMS:-}" ]; then
  ARMS="h3_clean_up h3_kgw_up h3_clean_tp h3_kgw_tp"
  if [ "${RUN_ANCHORS}" = "1" ]; then
    ARMS="h3_clean_vanilla h3_kgw_vanilla ${ARMS}"
  fi
fi

for ARM in ${ARMS}; do
  DATA_FILE="${ARM_DATA[${ARM}]}"
  if [ ! -f "${DATA_FILE}" ]; then
    echo "[ERROR] Missing training parquet for ${ARM}: ${DATA_FILE}" >&2
    exit 1
  fi

  for SEED in ${SEEDS}; do
    MODEL_NAME="${ARM}_s${SEED}"
    RUN_DIR="${CKPT_ROOT}/${MODEL_NAME}"
    HF_DIR="${RUN_DIR}/hf_model"

    if [ "${SKIP_TRAIN}" != "1" ]; then
      if [ -f "${HF_DIR}/config.json" ]; then
        echo "[SKIP TRAIN] ${MODEL_NAME} already trained -> ${HF_DIR}"
      else
        echo "--- [H3 Train] ${MODEL_NAME} (seed=${SEED}, data=${DATA_FILE}) ---"
        EXTRA_TRAIN=()
        [ -n "${MAX_SAMPLES}" ] && EXTRA_TRAIN+=(--max-samples "${MAX_SAMPLES}")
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
          --seed "${SEED}" \
          "${EXTRA_TRAIN[@]}"
      fi
    fi

    if [ "${SKIP_EVAL}" != "1" ]; then
      echo "--- [H3 Eval] ${MODEL_NAME} ---"
      EXTRA_EVAL=()
      if [ "${RUN_BASIN_SCAN}" = "1" ]; then
        EXTRA_EVAL+=(--run-basin-scan)
      fi
      if [ "${SKIP_PPL}" = "1" ]; then
        EXTRA_EVAL+=(--skip-ppl)
      fi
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
        "${EXTRA_EVAL[@]}"
    fi
  done
done

echo "--- [H3 Summarize] Aggregating mean +/- std & paired tests ---"
SEEDS_CSV="$(echo "${SEEDS}" | tr ' ' ',')"
python diagnostics/exp1_h3_clean_paraphrase/summarize_h3.py \
  --input-dir "${OUT_DIR}" \
  --out-prefix "${OUT_DIR}/exp_h3_summary" \
  --seeds "${SEEDS_CSV}"

echo "=== [Exp H3] DONE $(date -Iseconds) -> ${OUT_DIR}/exp_h3_summary.md ==="
