#!/usr/bin/env bash
# ==============================================================================
# Offline 4-Round Self-Iterating Unmatched-Position Supervision Search (M3-U)
# ==============================================================================
# Pits Track A (on M1+M2) vs Track B (on M1+M2 + Balanced Pair-Graph) across 5
# literature-grounded unmatched-token mechanisms:
#   - Prefix-InfoNCE (MoCo/InfoNCE corpus-wide contrasting, provably 0 WM bias)
#   - Base-KL Trust-Region Anchor (LwF/PPO)
#   - Mean-Teacher / DINO EMA-KL
#   - FixMatch / Kirchenbauer Entropy-Gated Safe CE
#   - Full-Corpus 100% Partition Hybrids (M + U_corp + U_sing)
#
# Usage on server (~/EasyGAD):
#   FAST_SCREEN=1 bash diagnostics/m3u_search/run_m3u_search.sh 2
#   # Multi-GPU parallel (file-lock auto-sharded):
#   # Terminal 1: FAST_SCREEN=1 bash diagnostics/m3u_search/run_m3u_search.sh 1
#   # Terminal 2: FAST_SCREEN=1 bash diagnostics/m3u_search/run_m3u_search.sh 2
# ==============================================================================
set -euo pipefail
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export VLLM_USE_V1=0
export TOKENIZERS_PARALLELISM=false

GPU_ID="${1:-0}"
ROUNDS="${ROUNDS:-1,2,3,4}"
DOMAINS="${DOMAINS:-dolly,math}"
FAST_SCREEN="${FAST_SCREEN:-1}"
OUT_DIR="${OUT_DIR:-diagnostics/results/m3u_search}"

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

EXTRA=()
if [ "${FAST_SCREEN}" = "1" ]; then
  EXTRA+=(--no-squad-screen)
fi

echo "============================================================================"
echo "[M3-U Auto-Search] Started $(date -Iseconds) | GPU=${GPU_ID}"
echo "  ROUNDS=${ROUNDS} | DOMAINS=${DOMAINS} | FAST_SCREEN=${FAST_SCREEN}"
echo "  LEADERBOARD=${OUT_DIR}/M3U_LEADERBOARD.md"
echo "============================================================================"

python diagnostics/m3u_search/auto_search_m3u.py \
  --gpu "${GPU_ID}" \
  --rounds "${ROUNDS}" \
  --domains "${DOMAINS}" \
  --out-dir "${OUT_DIR}" \
  "${EXTRA[@]}"
