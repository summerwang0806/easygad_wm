#!/usr/bin/env bash
# ==============================================================================
# Matched Distillation — Complete WM-Basin 100x450 + Sander'24 + Random-Control
# ==============================================================================
# Modes (first positional arg):
#   wm_only   : Run ONLY WM-Basin 100x450 + Sander'24 on already-trained
#               `wd_11_matched_b8_k1_s42` (preserves existing Open-Weight / Basin /
#               Dolly / lm-eval fields in eval_record.json; ~18 min).
#   randctrl  : Train `wd_11_matched_b8_k1_randctrl_s42` with `--random-control`
#               (exact same hyperparams/data/seed, only breaks prefix matching)
#               and run ALL 5 evaluation pillars (~45 min).
#   all       : Run `wm_only` followed by `randctrl` sequentially on 1 GPU.
#
# Recommended 2-GPU parallel usage (e.g., GPU 3 has ~24GB free, GPU 2 has ~49GB free):
#   bash warmup_debias/11_matched_distillation/run_full_and_randctrl.sh wm_only 3
#   bash warmup_debias/11_matched_distillation/run_full_and_randctrl.sh randctrl 2
#
# Single-GPU sequential usage (e.g., GPU 2):
#   bash warmup_debias/11_matched_distillation/run_full_and_randctrl.sh all 2
# ==============================================================================
set -euo pipefail
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export VLLM_USE_V1=0

MODE="${1:-all}"
if [ $# -ge 2 ] && [ -n "${2:-}" ]; then
  export CUDA_VISIBLE_DEVICES="$2"
elif [ -z "${CUDA_VISIBLE_DEVICES:-}" ]; then
  export CUDA_VISIBLE_DEVICES="2"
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
SUSPECTS_SUBDIR="${SUSPECTS_SUBDIR:-suspects_mw100_diag}"
CKPT_ROOT="${CKPT_ROOT:-checkpoints/warmup_debias_matched}"
OUT_DIR="${OUT_DIR:-diagnostics/results/matched_distillation}"

# Safe VRAM defaults for shared A100-40GB / A100-80GB cards
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.35}"
GRAD_BS="${GRAD_BS:-4}"
EVAL_BS="${EVAL_BS:-16}"
SEED="${SEED:-42}"
RADIUS_2D="${RADIUS_2D:-8.422735}"
RADIUS_1D="${RADIUS_1D:-11.230313}"
LMEVAL_FEWSHOT="${LMEVAL_FEWSHOT:-0}"
LMEVAL_BS="${LMEVAL_BS:-16}"
LMEVAL_SEED="${LMEVAL_SEED:-42}"

mkdir -p "${CKPT_ROOT}" "${OUT_DIR}"
LOG_FILE="${OUT_DIR}/run_${MODE}_gpu${CUDA_VISIBLE_DEVICES}.log"
exec > >(tee -a "${LOG_FILE}") 2>&1

echo "============================================================================"
echo "[Matched Full & RandCtrl] MODE=${MODE} | GPU=${CUDA_VISIBLE_DEVICES} | $(date -Iseconds)"
echo "  GPU_MEM_UTIL=${GPU_MEM_UTIL} GRAD_BS=${GRAD_BS} EVAL_BS=${EVAL_BS}"
echo "============================================================================"

run_wm_only() {
  local MODEL_NAME="wd_11_matched_b8_k1_s${SEED}"
  local HF_DIR="${CKPT_ROOT}/${MODEL_NAME}/hf_model"
  if [ ! -f "${HF_DIR}/config.json" ]; then
    echo "[ERROR] Expected trained checkpoint not found: ${HF_DIR}" >&2
    exit 1
  fi
  echo "--- [wm_only] Completing WM-Basin 100x450 + Sander'24 for ${MODEL_NAME} ---"
  python diagnostics/common/eval_suite.py \
    --model-name "${MODEL_NAME}" \
    --model-path "${HF_DIR}" \
    --group "wd_11_matched_b8_k1" \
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
    --run-wm-basin \
    --run-sander
}

run_randctrl() {
  local MODEL_NAME="wd_11_matched_b8_k1_randctrl_s${SEED}"
  local RUN_DIR="${CKPT_ROOT}/${MODEL_NAME}"
  local HF_DIR="${RUN_DIR}/hf_model"

  if [ -f "${HF_DIR}/config.json" ] && [ "${OVERWRITE_TRAIN:-0}" != "1" ]; then
    echo "--- [randctrl] [SKIP TRAIN] ${MODEL_NAME} already exists -> ${HF_DIR} ---"
  else
    echo "--- [randctrl] Training ${MODEL_NAME} (--random-control breaks prefix matching) ---"
    python warmup_debias/11_matched_distillation/train.py \
      --train-file "${TRAIN_DATA}" \
      --output-dir "${RUN_DIR}" \
      --epochs 1 \
      --batch-size 8 \
      --micro-batch-size 2 \
      --lr 1e-6 \
      --weight-decay 0.01 \
      --grad-clip 0.2 \
      --warmup-ratio 0.03 \
      --lr-schedule constant \
      --stop-weight 1.0 \
      --num-partners 1 \
      --random-control \
      --seed "${SEED}"
  fi

  mkdir -p "${OUT_DIR}/${MODEL_NAME}"
  if [ -f "${RUN_DIR}/train_summary.json" ]; then
    cp -f "${RUN_DIR}/train_summary.json" "${OUT_DIR}/${MODEL_NAME}/train_summary.json"
  fi

  echo "--- [randctrl] Running FULL 5-pillar eval on ${MODEL_NAME} ---"
  python diagnostics/common/eval_suite.py \
    --model-name "${MODEL_NAME}" \
    --model-path "${HF_DIR}" \
    --group "wd_11_matched_b8_k1_randctrl" \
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
    --run-basin-scan \
    --run-dolly-quality \
    --run-lmeval
}

refresh_summaries() {
  echo "--- Refreshing unified summary tables ---"
  python diagnostics/common/summarize.py \
    --input-dir "${OUT_DIR}" \
    --out-prefix "${OUT_DIR}/matched_summary" \
    --title "Matched Distillation (Method 2) — Full Evaluation & Random-Control Ablation" \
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
}

case "${MODE}" in
  wm_only)
    run_wm_only
    refresh_summaries
    ;;
  randctrl)
    run_randctrl
    refresh_summaries
    ;;
  all)
    run_wm_only
    run_randctrl
    refresh_summaries
    ;;
  *)
    echo "[ERROR] Unknown mode '${MODE}'. Expected: wm_only | randctrl | all" >&2
    exit 1
    ;;
esac

echo "============================================================================"
echo "[Matched Full & RandCtrl] DONE MODE=${MODE} $(date -Iseconds)"
echo "  Summary table : ${OUT_DIR}/FAST_RESULTS.md"
echo "============================================================================"
