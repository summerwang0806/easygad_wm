#!/usr/bin/env bash
# ONE-COMMAND MULTI-TMUX LAUNCHER for Round 3 (Hyperparameter-Free Route 1 vs Route 2 Showdown).
# Creates 2 independent detached tmux sessions so each GPU prints live to its own terminal:
#   - wm_r3_route1 (default GPU 2) : Auto-Wiener-Curv -> Auto-Sqrt-Curv -> Auto-Proj-Curv (Route 1)
#   - wm_r3_route2 (default GPU 1) : Dual-AdaptivePoE+Curv -> Dual-ConfReg+Curv (Route 2)
#
# Optional GPU override:
#   GPU_ROUTE1=0 GPU_ROUTE2=1 bash warmup_debias/scripts/launch_round3_tmux.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"

GPU_ROUTE1="${GPU_ROUTE1:-2}"
GPU_ROUTE2="${GPU_ROUTE2:-1}"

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

launch_session "wm_r3_route1" "route1" "${GPU_ROUTE1}"
launch_session "wm_r3_route2" "route2" "${GPU_ROUTE2}"

echo ""
echo "All Round 3 GPU jobs submitted!"
echo "  Watch Route 1 (GPU ${GPU_ROUTE1}) live: tmux attach -t wm_r3_route1"
echo "  Watch Route 2 (GPU ${GPU_ROUTE2}) live: tmux attach -t wm_r3_route2"
echo "  Check auto-updated 3-category report anytime: cat warmup_debias/MASTER_RESULTS.md"
