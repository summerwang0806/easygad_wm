#!/usr/bin/env bash
# ONE-COMMAND 3-GPU MULTI-TMUX LAUNCHER for Round 3 (Hyperparameter-Free Route 1 vs Route 2 Showdown).
# Splits 5 runs across 3 GPUs for maximum speed:
#   - wm_r3_gpu0 (default GPU 0, 40GB free) : Auto-Wiener-Curv -> Auto-Proj-Curv (Route 1 Core)
#   - wm_r3_gpu2 (default GPU 2, 40GB free) : Dual-AdaptivePoE+Curv -> Dual-ConfReg+Curv (Route 2 Full)
#   - wm_r3_gpu1 (default GPU 1, 42GB free) : Auto-Sqrt-Curv (Route 1 Sqrt Variant)
#
# Optional GPU override:
#   GPU_A=0 GPU_B=2 GPU_C=1 bash warmup_debias/scripts/launch_round3_tmux.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"

GPU_A="${GPU_A:-0}"
GPU_B="${GPU_B:-2}"
GPU_C="${GPU_C:-1}"

launch_session() {
  local name="$1"
  local role="$2"
  local gpu_id="$3"
  if tmux has-session -t "${name}" 2>/dev/null; then
    echo "[WARN] tmux session '${name}' already exists! Kill it first or attach to it."
    return 0
  fi
  tmux new-session -d -s "${name}" -c "${REPO_DIR}" \
    "bash warmup_debias/scripts/run_round3_worker.sh ${role} ${gpu_id}; echo '=== PRESS ENTER TO EXIT ==='; read"
  echo "[Launched] tmux session '${name}' (role=${role}, gpu=${gpu_id})"
}

launch_session "wm_r3_gpu0" "route1_core" "${GPU_A}"
launch_session "wm_r3_gpu2" "route2_all"  "${GPU_B}"
launch_session "wm_r3_gpu1" "route1_sqrt" "${GPU_C}"

echo ""
echo "All Round 3 3-GPU jobs submitted!"
echo "  Watch GPU ${GPU_A} (Route 1 Core) : tmux attach -t wm_r3_gpu0"
echo "  Watch GPU ${GPU_B} (Route 2 All)  : tmux attach -t wm_r3_gpu2"
echo "  Watch GPU ${GPU_C} (Route 1 Sqrt) : tmux attach -t wm_r3_gpu1"
echo "  Check auto-updated report anytime : cat warmup_debias/MASTER_RESULTS.md"
