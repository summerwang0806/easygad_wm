#!/usr/bin/env bash
# ONE-COMMAND MULTI-TMUX LAUNCHER for Round 2 (GPU 2: 40GB free, GPU 1: 44GB free).
# Creates 2 independent detached tmux sessions so each GPU prints live to its own terminal:
#   - wm_r2_gpu2 : Curv-AdamW (b=2,lr=3e-6) -> Curv-AdamW (b=1,lr=2e-6) -> Combo PoE+Curv
#   - wm_r2_gpu1 : PoE (a=0.4) -> PoE (bias_lr=1e-6, a=0.7)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"

launch_session() {
  local name="$1"
  local role="$2"
  if tmux has-session -t "${name}" 2>/dev/null; then
    echo "[WARN] tmux session '${name}' already exists! Kill it first or attach to it."
    return 0
  fi
  tmux new-session -d -s "${name}" -c "${REPO_DIR}" \
    "bash warmup_debias/scripts/run_round2_worker.sh ${role}; echo '=== PRESS ENTER TO EXIT ==='; read"
  echo "[Launched] tmux session '${name}' (role=${role})"
}

launch_session "wm_r2_gpu2" "gpu2"
launch_session "wm_r2_gpu1" "gpu1"

echo ""
echo "All Round 2 GPU jobs submitted!"
echo "  Watch GPU 2 live: tmux attach -t wm_r2_gpu2"
echo "  Watch GPU 1 live: tmux attach -t wm_r2_gpu1"
echo "  Check auto-updated 3-category report anytime: cat warmup_debias/MASTER_RESULTS.md"
