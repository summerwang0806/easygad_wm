#!/usr/bin/env bash
# ==============================================================================
# Matched Distillation (Method 2) — One-Click Train + Fast 4-Pillar Evaluation
# ==============================================================================
# Skips slow 45,000-prompt WM-Basin 100x450 black-box AUROC & 32B Judge, and runs:
#   0. CPU self-test: verifies exact watermark bias invariance (gb == 0) & chunking
#   1. Warmup SFT training (`11_matched_distillation/train.py`, fp32 master weights)
#   2. Fast 4-Pillar Evaluation (`diagnostics/common/eval_suite.py`):
#        - White-box homologous displacement + 3D/1D own-axis watermark basin plot
#        - Open-Weight white-box detection (`orig.` 512 + `train` 1,600 traces)
#        - Dolly-500 fast KGW black-box stats + ROUGE-L + Repetition + Llama-3-8B PPL
#        - 0-shot `lm-evaluation-harness` (ARC-Easy, HellaSwag, PIQA, BoolQ, LAMBADA)
#   3. Side-by-side summary table (`FAST_RESULTS.md` + `matched_summary.md`)
#
# Usage on server (~/EasyGAD):
#   bash warmup_debias/11_matched_distillation/run_server_fast.sh 0
#   # or:
#   CUDA_VISIBLE_DEVICES=0 bash warmup_debias/11_matched_distillation/run_server_fast.sh
#
# Optional environment overrides:
#   BATCH_SIZE=8          # Global cross-response matching pool size (try 16 for higher match %)
#   MATCH_POOL_SIZE=128   # Regroup shuffled responses before batching (default 0)
#   FULL_AUDIT=1          # Include WM-Basin and Sander24 on the same checkpoint
#   MICRO_BS=2            # Per-forward GPU micro-batch size (exact equivalence to BATCH_SIZE)
#   NUM_PARTNERS=1        # Random partners drawn per eligible token (try 4 for lower variance)
#   STOP_WEIGHT=1.0       # Binary EOS stopping hazard weight (1.0 = exact chain-rule weight)
#   LR=1e-6               # Learning rate (matches EasyGAD & Vanilla SFT fp32 = 1e-6)
#   SEEDS="42"            # Space-separated seeds
#   SKIP_TRAIN=0 SKIP_EVAL=0 OVERWRITE_TRAIN=0 OVERWRITE_EVAL=0 SKIP_PPL=0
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

TRAIN_DATA="${TRAIN_DATA:-data/dolly15k_qwen2_5_14b_kgw_gamma0.5_delta3_newtrain.parquet}"
WORK_DIR="${WORK_DIR:-wm_basin_work}"
CKPT_ROOT="${CKPT_ROOT:-checkpoints/warmup_debias_matched}"
OUT_DIR="${OUT_DIR:-diagnostics/results/matched_distillation}"

BATCH_SIZE="${BATCH_SIZE:-8}"
MICRO_BS="${MICRO_BS:-2}"
NUM_PARTNERS="${NUM_PARTNERS:-1}"
MATCH_POOL_SIZE="${MATCH_POOL_SIZE:-0}"
STOP_WEIGHT="${STOP_WEIGHT:-1.0}"
LR="${LR:-1e-6}"
EPOCHS="${EPOCHS:-1}"
SEEDS="${SEEDS:-42}"
EXCLUDE_FIRST_TOKEN="${EXCLUDE_FIRST_TOKEN:-0}"

SKIP_TRAIN="${SKIP_TRAIN:-0}"
SKIP_EVAL="${SKIP_EVAL:-0}"
OVERWRITE_TRAIN="${OVERWRITE_TRAIN:-0}"
OVERWRITE_EVAL="${OVERWRITE_EVAL:-0}"
SKIP_PPL="${SKIP_PPL:-0}"

GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.55}"
EVAL_BS="${EVAL_BS:-16}"
RADIUS_2D="${RADIUS_2D:-8.422735}"
RADIUS_1D="${RADIUS_1D:-11.230313}"
LMEVAL_FEWSHOT="${LMEVAL_FEWSHOT:-0}"
LMEVAL_BS="${LMEVAL_BS:-16}"
LMEVAL_SEED="${LMEVAL_SEED:-42}"
MAX_SAMPLES="${MAX_SAMPLES:-}"
MAX_STEPS="${MAX_STEPS:-}"

mkdir -p "${CKPT_ROOT}" "${OUT_DIR}"
LOG_FILE="${OUT_DIR}/run_fast.log"
exec > >(tee -a "${LOG_FILE}") 2>&1

echo "============================================================================"
echo "[Matched Distillation] Started $(date -Iseconds) | GPU=${CUDA_VISIBLE_DEVICES}"
echo "  DATA=${TRAIN_DATA}"
echo "  BATCH_SIZE=${BATCH_SIZE} MICRO_BS=${MICRO_BS} NUM_PARTNERS=${NUM_PARTNERS} STOP_WEIGHT=${STOP_WEIGHT} LR=${LR}"
echo "  OUT_DIR=${OUT_DIR}"
echo "============================================================================"

echo "--- [Stage 0/3] CPU Mathematical Self-Test (loss.py) ---"
python warmup_debias/11_matched_distillation/loss.py

if [ ! -f "${TRAIN_DATA}" ]; then
  echo "[ERROR] Missing watermarked training parquet: ${TRAIN_DATA}" >&2
  exit 1
fi

TAG="wd_11_matched_b${BATCH_SIZE}_k${NUM_PARTNERS}"
if [ "${MATCH_POOL_SIZE}" != "0" ]; then
  TAG="${TAG}_pool${MATCH_POOL_SIZE}"
fi
if [ "${STOP_WEIGHT}" != "1.0" ] && [ "${STOP_WEIGHT}" != "1" ]; then
  TAG="${TAG}_sw${STOP_WEIGHT}"
fi
if [ "${LR}" != "1e-6" ]; then
  TAG="${TAG}_lr${LR}"
fi
if [ "${EXCLUDE_FIRST_TOKEN}" = "1" ]; then
  TAG="${TAG}_nofirst"
fi

for SEED in ${SEEDS}; do
  MODEL_NAME="${TAG}_s${SEED}"
  RUN_DIR="${CKPT_ROOT}/${MODEL_NAME}"
  HF_DIR="${RUN_DIR}/hf_model"

  if [ "${SKIP_TRAIN}" != "1" ]; then
    if [ -f "${HF_DIR}/config.json" ] && [ "${OVERWRITE_TRAIN}" != "1" ]; then
      echo "--- [Stage 1/3] [SKIP TRAIN] ${MODEL_NAME} already exists -> ${HF_DIR} ---"
    else
      echo "--- [Stage 1/3] Training ${MODEL_NAME} ---"
      EXTRA_TRAIN=()
      [ -n "${MAX_SAMPLES}" ] && EXTRA_TRAIN+=(--max-samples "${MAX_SAMPLES}")
      [ -n "${MAX_STEPS}" ] && EXTRA_TRAIN+=(--max-steps "${MAX_STEPS}")
      [ "${EXCLUDE_FIRST_TOKEN}" = "1" ] && EXTRA_TRAIN+=(--exclude-first-token)

      python warmup_debias/11_matched_distillation/train.py \
        --train-file "${TRAIN_DATA}" \
        --output-dir "${RUN_DIR}" \
        --epochs "${EPOCHS}" \
        --batch-size "${BATCH_SIZE}" \
        --micro-batch-size "${MICRO_BS}" \
        --lr "${LR}" \
        --weight-decay 0.01 \
        --grad-clip 0.2 \
        --warmup-ratio 0.03 \
        --lr-schedule constant \
        --stop-weight "${STOP_WEIGHT}" \
        --num-partners "${NUM_PARTNERS}" \
        --match-pool-size "${MATCH_POOL_SIZE}" \
        --seed "${SEED}" \
        "${EXTRA_TRAIN[@]}"
    fi
  fi

  if [ "${SKIP_EVAL}" != "1" ]; then
    echo "--- [Stage 2/3] Evaluating ${MODEL_NAME} (FULL_AUDIT=${FULL_AUDIT:-0}) ---"
    EXTRA_EVAL=()
    if [ "${FULL_AUDIT:-0}" = "1" ]; then
      EXTRA_EVAL+=(--run-wm-basin --run-sander --grad-batch-size "${GRAD_BS:-4}")
    fi
    [ "${SKIP_PPL}" = "1" ] && EXTRA_EVAL+=(--skip-ppl)
    [ "${OVERWRITE_EVAL}" = "1" ] && EXTRA_EVAL+=(--overwrite)

    python diagnostics/common/eval_suite.py \
      --model-name "${MODEL_NAME}" \
      --model-path "${HF_DIR}" \
      --group "${TAG}" \
      --seed "${SEED}" \
      --work-dir "${WORK_DIR}" \
      --out-dir "${OUT_DIR}" \
      --ref-model-name wd_d3f_01_vanilla \
      --task-ctrl-name clean_warmup_control \
      --radius-2d "${RADIUS_2D}" \
      --radius-1d "${RADIUS_1D}" \
      --gpu-memory-utilization "${GPU_MEM_UTIL}" \
      --eval-batch-size "${EVAL_BS}" \
      --lmeval-fewshot "${LMEVAL_FEWSHOT}" \
      --lmeval-batch-size "${LMEVAL_BS}" \
      --lmeval-seed "${LMEVAL_SEED}" \
      --run-open-weight \
      --run-displacement \
      --run-basin-scan \
      --run-dolly-quality \
      --run-lmeval \
      "${EXTRA_EVAL[@]}"

    if [ "${SKIP_FIG3_SHARP:-0}" != "1" ]; then
      echo "--- [Stage 2b/3] Rendering Fig. 3 Wide-Radius Basin Plot (±75 / ±150) for ${MODEL_NAME} ---"
      python wm_basin/15_plot_fig3_sharp.py \
        --work-dir "${WORK_DIR}" \
        --out-dir "${OUT_DIR}/${MODEL_NAME}/fig3_sharp" \
        --radius-2d "${FIG3_RADIUS_2D:-75}" \
        --radius-1d "${FIG3_RADIUS_1D:-150}" \
        --eval-batch-size "${EVAL_BS}" \
        --extra-model "${MODEL_NAME}=${HF_DIR}" \
        --models wd_d3f_01_vanilla "${MODEL_NAME}" clean_warmup_control
    fi
  fi
done

echo "--- [Stage 3/3] Generating Comparison Tables & Basin Plot Index ---"
python diagnostics/common/summarize.py \
  --input-dir "${OUT_DIR}" \
  --out-prefix "${OUT_DIR}/matched_summary" \
  --title "Matched Distillation (Method 2) — Fast Evaluation Summary" \
  --include-refs \
    base_qwen25_05b \
    clean_warmup_control \
    wd_d3f_01_vanilla \
    up_dipper_delta3_warmup \
    tp_delta3_warmup \
    wd_r3_dual_conf_reg

python warmup_debias/11_matched_distillation/summarize_fast.py \
  --input-dir "${OUT_DIR}" \
  --output-md "${OUT_DIR}/FAST_RESULTS.md"

echo "============================================================================"
echo "[Matched Distillation] ALL DONE $(date -Iseconds)"
echo "  1. Full 4-Pillar Markdown Table : ${OUT_DIR}/FAST_RESULTS.md"
echo "  2. 3D/1D Watermark Basin PNG(s) : ${OUT_DIR}/*/basin_*.png"
echo "  3. Detailed JSON Record(s)      : ${OUT_DIR}/*/eval_record.json"
echo "============================================================================"
