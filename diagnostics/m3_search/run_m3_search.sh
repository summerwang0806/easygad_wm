#!/usr/bin/env bash
# ==============================================================================
# Offline 4-Round Self-Iterating M3 Search Launcher (Multi-GPU Cooperative)
# ==============================================================================
# Usage on server (~/EasyGAD):
#   # Single GPU (e.g. GPU 0):
#   bash diagnostics/m3_search/run_m3_search.sh 0
#
#   # Multi-GPU parallel (3x faster! Run in 3 terminals; shares atomic queue):
#   bash diagnostics/m3_search/run_m3_search.sh 0
#   bash diagnostics/m3_search/run_m3_search.sh 3
#   bash diagnostics/m3_search/run_m3_search.sh 6
#
#   # Fast screening mode (~2x faster Rounds 1-3, skips SQuAD until Round 4):
#   FAST_SCREEN=1 bash diagnostics/m3_search/run_m3_search.sh 0
# ==============================================================================
set -euo pipefail
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export VLLM_USE_V1=0
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export HF_DATASETS_OFFLINE="${HF_DATASETS_OFFLINE:-1}"

GPU_ID="${1:-0}"
ROUNDS="${ROUNDS:-0,1,2,3,4}"
DOMAINS="${DOMAINS:-dolly,math}"
FAST_SCREEN="${FAST_SCREEN:-0}"
OUT_DIR="${OUT_DIR:-diagnostics/results/m3_search}"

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

EXTRA_FLAGS=()
if [ "${FAST_SCREEN}" = "1" ]; then
  EXTRA_FLAGS+=(--no-squad-screen)
fi

mkdir -p "${OUT_DIR}"
echo "============================================================================"
echo "[M3 Auto-Search] Started $(date -Iseconds) | GPU=${GPU_ID}"
echo "  ROUNDS=${ROUNDS} | DOMAINS=${DOMAINS} | FAST_SCREEN=${FAST_SCREEN}"
echo "  LEADERBOARD=${OUT_DIR}/M3_LEADERBOARD.md"
echo "============================================================================"

python diagnostics/m3_search/auto_search_m3.py \
  --gpu "${GPU_ID}" \
  --rounds "${ROUNDS}" \
  --domains "${DOMAINS}" \
  --out-dir "${OUT_DIR}" \
  "${EXTRA_FLAGS[@]}"
