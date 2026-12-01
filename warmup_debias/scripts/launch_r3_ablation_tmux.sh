#!/usr/bin/env bash
# ONE-COMMAND 3-GPU ABLATION LAUNCHER for ConfReg (wd_r3_dual_conf_reg).
# Runs 3 clean, hyperparameter-free ablations in parallel (1 per GPU, ~40 min total):
#   - wm_abl_pure     (GPU_1, default 0): Pure ConfReg + Vanilla AdamW (removes Wiener Curv)
#   - wm_abl_nobias   (GPU_2, default 6): ConfReg w/o Bias Gate (w_soft = u_t only, no step-1 bias model)
#   - wm_abl_nou      (GPU_3, default 2): ConfReg w/o Uncertainty Gate (hard w_soft = I[Delta > 0])
#
# Override GPUs as needed based on nvidia-smi:
#   GPU_1=0 GPU_2=6 GPU_3=3 bash warmup_debias/scripts/launch_r3_ablation_tmux.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"

GPU_1="${GPU_1:-0}"
GPU_2="${GPU_2:-6}"
GPU_3="${GPU_3:-2}"

launch_session() {
  local name="$1"
  local role="$2"
  local gpu_id="$3"
  if tmux has-session -t "${name}" 2>/dev/null; then
    echo "[WARN] tmux session '${name}' already exists! Kill it first or attach to it."
    return 0
  fi
  tmux new-session -d -s "${name}" -c "${REPO_DIR}" \
    "bash warmup_debias/scripts/run_r3_ablation_worker.sh ${role} ${gpu_id}; echo '=== PRESS ENTER TO EXIT ==='; read"
  echo "[Launched] tmux session '${name}' (role=${role}, gpu=${gpu_id})"
}

launch_session "wm_abl_pure"   "pure_conf_reg" "${GPU_1}"
launch_session "wm_abl_nobias" "no_bias_gate"  "${GPU_2}"
launch_session "wm_abl_nou"    "no_u_gate"     "${GPU_3}"

echo ""
echo "All 3 ConfReg ablation jobs submitted!"
echo "  Watch Pure ConfReg (GPU ${GPU_1})   : tmux attach -t wm_abl_pure"
echo "  Watch No-Bias-Gate (GPU ${GPU_2})   : tmux attach -t wm_abl_nobias"
echo "  Watch No-U-Gate    (GPU ${GPU_3})   : tmux attach -t wm_abl_nou"
echo "  Check auto-updated report anytime   : cat warmup_debias/MASTER_RESULTS.md | grep r3"
