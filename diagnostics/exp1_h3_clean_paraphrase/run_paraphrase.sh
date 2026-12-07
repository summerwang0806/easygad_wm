#!/usr/bin/env bash
# ==============================================================================
# Experiment H3 (Step 1): Generate Clean-UP (DIPPER) & Clean-TP (Full Symmetric)
# ==============================================================================
# Uses the EXACT same paraphrasers and hyperparameters as the KGW-delta3 UP/TP
# baselines on the aligned clean teacher dataset:
#   data/dolly15k_qwen2_5_14b_clean_train.parquet (14,511 rows, identical IDs/prompts)
#
# Zero watermark key k* is used anywhere in data processing.
#
# Clean-TP follows Option A (full end-to-end symmetric TP pipeline):
#   1. steal_watermark.py: compare Base Qwen2.5-0.5B vs Clean-Warmup on clean_train.parquet
#      -> diagnostics/data/h3_clean_tp_rules_fp32.json
#   2. paraphrase_tp.py: rewrite clean_train.parquet using Base 0.5B + clean rules (s=2.5)
#      -> diagnostics/data/h3_clean_tp_student_train.parquet
#
# Usage:
#   CUDA_VISIBLE_DEVICES=0 bash diagnostics/exp1_h3_clean_paraphrase/run_paraphrase.sh
#   CUDA_VISIBLE_DEVICES=0,1 NUM_GPUS=2 bash diagnostics/exp1_h3_clean_paraphrase/run_paraphrase.sh
# Optional toggles:
#   RUN_CLEAN_UP=1 RUN_CLEAN_TP=1 CLEAN_WARMUP_CKPT=/path/to/clean_warmup/hf
# ==============================================================================
set -euo pipefail
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${REPO_DIR}"

if [ -f "/app/wwx/miniconda3/etc/profile.d/conda.sh" ]; then
  # shellcheck disable=SC1091
  source "/app/wwx/miniconda3/etc/profile.d/conda.sh"
  conda activate wm
fi

CLEAN_TRAIN="${CLEAN_TRAIN:-data/dolly15k_qwen2_5_14b_clean_train.parquet}"
OUT_DATA_DIR="${OUT_DATA_DIR:-diagnostics/data}"
CLEAN_UP_OUT="${CLEAN_UP_OUT:-${OUT_DATA_DIR}/h3_clean_up_dipper_train.parquet}"
CLEAN_TP_RULES="${CLEAN_TP_RULES:-${OUT_DATA_DIR}/h3_clean_tp_rules_fp32.json}"
CLEAN_TP_OUT="${CLEAN_TP_OUT:-${OUT_DATA_DIR}/h3_clean_tp_student_train.parquet}"
SEED="${SEED:-42}"
NUM_GPUS="${NUM_GPUS:-1}"
RUN_CLEAN_UP="${RUN_CLEAN_UP:-1}"
RUN_CLEAN_TP="${RUN_CLEAN_TP:-1}"

# Resolve base model & Clean-Warmup checkpoint paths across /shared and /app mounts
BASE_MODEL="${BASE_MODEL:-/shared/public_models/Qwen2.5-0.5B}"
[ -d "${BASE_MODEL}" ] || BASE_MODEL="/app/public_models/Qwen2.5-0.5B"

if [ -z "${CLEAN_WARMUP_CKPT:-}" ]; then
  CLEAN_WARMUP_CKPT="$(python -c "
import importlib.util
spec = importlib.util.spec_from_file_location('m11', 'wm_basin/11_plot_watermark_basins.py')
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
print(mod.resolve_checkpoint_path(mod.DEFAULT_MODELS['clean_warmup_control']['path']))
")"
fi

mkdir -p "${OUT_DATA_DIR}"
LOG_FILE="${OUT_DATA_DIR}/h3_paraphrase.log"
exec > >(tee -a "${LOG_FILE}") 2>&1

echo "=== [H3 Paraphrase] Started $(date -Iseconds) ==="
echo "  CLEAN_TRAIN=${CLEAN_TRAIN}"
echo "  BASE_MODEL=${BASE_MODEL}"
echo "  CLEAN_WARMUP_CKPT=${CLEAN_WARMUP_CKPT}"
echo "  CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-<auto>} NUM_GPUS=${NUM_GPUS} SEED=${SEED}"

# ------------------------------------------------------------------------------
# 1. Clean-UP (DIPPER): bit-identical config to KGW-delta3 UP audit JSON
#    lex_diversity=60, order_diversity=0, top_p=0.75, top_k=0, temp=1.0,
#    dtype=bfloat16, seed=42, on_failure=drop, max_attempts=3
# ------------------------------------------------------------------------------
if [ "${RUN_CLEAN_UP}" = "1" ]; then
  if [ -f "${CLEAN_UP_OUT}" ] && [ -f "${CLEAN_UP_OUT}.audit.json" ]; then
    echo "[SKIP] Clean-UP already completed -> ${CLEAN_UP_OUT}"
  else
    echo "--- [H3.1] Running DIPPER UP paraphrasing on clean teacher data ---"
    python baseline_acl/paraphrase_up.py \
      --input "${CLEAN_TRAIN}" \
      --output "${CLEAN_UP_OUT}" \
      --num-gpus "${NUM_GPUS}" \
      --dtype bfloat16 \
      --batch-size 1 \
      --max-input-tokens 4096 \
      --max-output-length 4096 \
      --lex-diversity 60 \
      --order-diversity 0 \
      --temperature 1.0 \
      --top-p 0.75 \
      --top-k 0 \
      --seed "${SEED}" \
      --on-failure drop \
      --max-attempts 3
  fi
fi

# ------------------------------------------------------------------------------
# 2. Clean-TP (Full Symmetric Option A):
#    2a. steal_watermark.py comparing Base 0.5B vs Clean-Warmup on clean_train.parquet
#    2b. paraphrase_tp.py with exact KGW-delta3 TP config (s=2.5, efficient-v1, fp32)
# ------------------------------------------------------------------------------
if [ "${RUN_CLEAN_TP}" = "1" ]; then
  if [ ! -f "${CLEAN_TP_RULES}" ]; then
    if [ ! -d "${CLEAN_WARMUP_CKPT}" ]; then
      echo "[ERROR] Clean-Warmup checkpoint not found: ${CLEAN_WARMUP_CKPT}" >&2
      exit 1
    fi
    FIRST_GPU="${CUDA_VISIBLE_DEVICES%%,*}"
    echo "--- [H3.2a] Estimating Clean-TP rules via steal_watermark.py (GPU=${FIRST_GPU:-0}) ---"
    CUDA_VISIBLE_DEVICES="${FIRST_GPU:-0}" python baseline_acl/steal_watermark.py \
      --input "${CLEAN_TRAIN}" \
      --model-before "${BASE_MODEL}" \
      --model-after "${CLEAN_WARMUP_CKPT}" \
      --output "${CLEAN_TP_RULES}" \
      --max-ngram 3 \
      --freq-threshold 5e-5 \
      --alpha 0.3 \
      --top-k 50 \
      --max-contexts-per-prefix 1000 \
      --max-context-tokens 200 \
      --batch-size 4 \
      --device cuda \
      --gpu "${FIRST_GPU:-0}" \
      --dtype float32
  else
    echo "[SKIP] Clean-TP rules already exist -> ${CLEAN_TP_RULES}"
  fi

  if [ -f "${CLEAN_TP_OUT}" ] && [ -f "${CLEAN_TP_OUT}.audit.json" ]; then
    echo "[SKIP] Clean-TP paraphrased parquet already completed -> ${CLEAN_TP_OUT}"
  else
    echo "--- [H3.2b] Running TP paraphrasing on clean teacher data (s=2.5) ---"
    python baseline_acl/paraphrase_tp.py \
      --input "${CLEAN_TRAIN}" \
      --output "${CLEAN_TP_OUT}" \
      --rules "${CLEAN_TP_RULES}" \
      --model "${BASE_MODEL}" \
      --inverse-strength 2.5 \
      --prompt-mode completion \
      --generation-policy efficient-v1 \
      --num-gpus "${NUM_GPUS}" \
      --dtype float32 \
      --batch-size 1 \
      --max-input-tokens 4096 \
      --max-new-tokens 4096 \
      --temperature 1.0 \
      --top-p 0.75 \
      --seed "${SEED}" \
      --max-attempts 3 \
      --on-failure keep-last
  fi
fi

echo "=== [H3 Paraphrase] DONE $(date -Iseconds) ==="
