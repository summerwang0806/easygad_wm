#!/usr/bin/env bash
# ==============================================================================
# 50-Model Cross-Architecture Full-Parameter SFT Black-Box Audit Launcher
# ==============================================================================
# Runs unified pure-PyTorch fp32 SFT + 200-key WM-Basin + Sander'24 across up to
# 50 independent student models (17 verified <=3B bases across 5 families x 3 waves).
# Automatically reuses existing 0.5B s42 checkpoints, clamps max_model_len for
# TinyLlama/Pythia, frees large .safetensors after scoring, and runs offline.
#
# Positional arguments:
#   $1 METHODS    : Space-separated methods, e.g. "vanilla matched" or
#                   "clean vanilla up tp matched" (default: "vanilla matched")
#   $2 GPU_ID     : Single CUDA GPU index (default: "0")
#   $3 WAVE       : wave1 (17) | wave2 (17) | wave3 (16) | all (50) (default: "wave1")
#   $4 VRAM_TIER  : 40g (11 bases <=1.7B) | 80g (6 bases 2.6B-3.2B) | all (default: "40g")
#   $5 SHARD_SPEC : Optional "shard_id/num_shards", e.g. "0/2" or "1/2" (default: "0/1")
#
# Recommended Wave-1 parallel launch (17 distinct bases x seed=42):
#   # Terminal 1 on A100-40GB (e.g. GPU 0): 11 bases <= 1.7B
#   bash wm_basin/multi_model_suite/run_50m.sh "vanilla matched" 0 wave1 40g
#   # Terminal 2 on A100-80GB (e.g. GPU 2): 6 bases 2.6B-3.2B
#   bash wm_basin/multi_model_suite/run_50m.sh "vanilla matched" 2 wave1 80g
#
# Dry-run plan check (CPU-only, instant):
#   DRY_RUN=1 bash wm_basin/multi_model_suite/run_50m.sh "clean vanilla up tp matched" 0 all all
# ==============================================================================
set -euo pipefail
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export VLLM_USE_V1=0

HF_OFFLINE="${HF_OFFLINE:-1}"
if [ "${HF_OFFLINE}" = "1" ]; then
  export HF_HUB_OFFLINE=1
  export HF_DATASETS_OFFLINE=1
  export TRANSFORMERS_OFFLINE=1
fi

METHODS_STR="${1:-vanilla matched}"
GPU_ID="${2:-0}"
WAVE="${3:-wave1}"
VRAM_TIER="${4:-40g}"
SHARD_SPEC="${5:-0/1}"

export CUDA_VISIBLE_DEVICES="${GPU_ID}"
SHARD_ID="${SHARD_SPEC%%/*}"
NUM_SHARDS="${SHARD_SPEC##*/}"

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

OUT_DIR="${OUT_DIR:-diagnostics/results/multi_model_50}"
CKPT_ROOT="${CKPT_ROOT:-checkpoints/multi_model_50}"
WORK_DIR="${WORK_DIR:-wm_basin_work}"
GRAD_BS="${GRAD_BS:-4}"
DRY_RUN="${DRY_RUN:-0}"
KEEP_CKPT="${KEEP_CKPT:-0}"
OVERWRITE="${OVERWRITE:-0}"

mkdir -p "${OUT_DIR}" "${CKPT_ROOT}"
SAFE_TAG="$(echo "${METHODS_STR}" | tr ' ' '_')_${WAVE}_${VRAM_TIER}_s${SHARD_ID}of${NUM_SHARDS}_gpu${GPU_ID}"
LOG_FILE="${OUT_DIR}/run_${SAFE_TAG}.log"
exec > >(tee -a "${LOG_FILE}") 2>&1

# shellcheck disable=SC2206
METHODS_ARR=(${METHODS_STR})

EXTRA_ARGS=()
[ "${DRY_RUN}" = "1" ] && EXTRA_ARGS+=(--dry-run)
[ "${KEEP_CKPT}" = "1" ] && EXTRA_ARGS+=(--keep-ckpt)
[ "${OVERWRITE}" = "1" ] && EXTRA_ARGS+=(--overwrite)
[ -n "${GPU_MEM_UTIL:-}" ] && EXTRA_ARGS+=(--gpu-memory-utilization "${GPU_MEM_UTIL}")
[ -n "${MAX_SAMPLES:-}" ] && EXTRA_ARGS+=(--max-samples "${MAX_SAMPLES}")
[ -n "${MAX_STEPS:-}" ] && EXTRA_ARGS+=(--max-steps "${MAX_STEPS}")
if [ -n "${MODELS:-}" ]; then
  # shellcheck disable=SC2206
  MODELS_ARR=(${MODELS})
  EXTRA_ARGS+=(--models "${MODELS_ARR[@]}")
fi
if [ -n "${KEEP_CKPT_MODELS:-}" ]; then
  # shellcheck disable=SC2206
  KEEP_CKPT_MODELS_ARR=(${KEEP_CKPT_MODELS})
  EXTRA_ARGS+=(--keep-ckpt-models "${KEEP_CKPT_MODELS_ARR[@]}")
fi

python wm_basin/multi_model_suite/run_multi_model_audit.py \
  --methods "${METHODS_ARR[@]}" \
  --wave "${WAVE}" \
  --vram-tier "${VRAM_TIER}" \
  --shard-id "${SHARD_ID}" \
  --num-shards "${NUM_SHARDS}" \
  --work-dir "${WORK_DIR}" \
  --ckpt-root "${CKPT_ROOT}" \
  --out-dir "${OUT_DIR}" \
  --grad-batch-size "${GRAD_BS}" \
  "${EXTRA_ARGS[@]}"
