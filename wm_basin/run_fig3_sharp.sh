#!/usr/bin/env bash
# ==============================================================================
# Wide-Radius Sharp Watermark Basin Plotting (Chang et al. Figure 3 Style)
# ==============================================================================
# Auto-probes the exact decay radius on Qwen2.5-0.5B (~15s), then scans and plots
# 4 core models on identical wide radii & unified vmax (~15 min total on 1 A100):
#   1. wd_d3f_01_vanilla       (Vanilla SFT delta=3 -> sharp deep purple canyon)
#   2. wd_11_matched_b8_k1_s42 (Matched Distillation Ours-2 -> flat yellow plain)
#   3. wd_r3_dual_conf_reg     (Dual ConfReg+Curv Ours-1 -> flat yellow plain)
#   4. clean_warmup_control    (Clean-Warmup reference -> flat yellow plain)
#
# Usage on server (~/EasyGAD):
#   bash wm_basin/run_fig3_sharp.sh 0
# Optional overrides:
#   RADIUS_2D=40 RADIUS_1D=80 GRID_N=41 SLICE_N=121 bash wm_basin/run_fig3_sharp.sh 0
#   MODELS="wd_d3f_01_vanilla wd_11_matched_b8_k1_s42" bash wm_basin/run_fig3_sharp.sh 0
# ==============================================================================
set -euo pipefail
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

if [ $# -ge 1 ] && [ -n "${1:-}" ]; then
  export CUDA_VISIBLE_DEVICES="$1"
elif [ -z "${CUDA_VISIBLE_DEVICES:-}" ]; then
  export CUDA_VISIBLE_DEVICES="0"
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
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

RADIUS_2D="${RADIUS_2D:-auto}"
RADIUS_1D="${RADIUS_1D:-auto}"
GRID_N="${GRID_N:-41}"
SLICE_N="${SLICE_N:-121}"
EVAL_BS="${EVAL_BS:-24}"
OUT_DIR="${OUT_DIR:-wm_basin/results/fig3_sharp}"
SMOOTH_2D="${SMOOTH_2D:-0.85}"
SMOOTH_1D="${SMOOTH_1D:-1.2}"

if [ -n "${MODELS:-}" ]; then
  # shellcheck disable=SC2206
  MODEL_ARGS=(${MODELS})
else
  MODEL_ARGS=(
    wd_d3f_01_vanilla
    wd_11_matched_b8_k1_s42
    wd_r3_dual_conf_reg
    clean_warmup_control
  )
fi

mkdir -p "${OUT_DIR}"
LOG_FILE="${OUT_DIR}/run_fig3_sharp.log"
exec > >(tee -a "${LOG_FILE}") 2>&1

echo "=== [Fig3 Sharp] Started $(date -Iseconds) | GPU=${CUDA_VISIBLE_DEVICES} ==="
echo "  MODELS=${MODEL_ARGS[*]}"
echo "  RADIUS_2D=${RADIUS_2D} RADIUS_1D=${RADIUS_1D} GRID_N=${GRID_N} SLICE_N=${SLICE_N}"

python wm_basin/15_plot_fig3_sharp.py \
  --work-dir wm_basin_work \
  --cache-subdir basin_grids_fig3_sharp \
  --out-dir "${OUT_DIR}" \
  --ref-model wd_d3f_01_vanilla \
  --task-ctrl clean_gad_control \
  --models "${MODEL_ARGS[@]}" \
  --radius-2d "${RADIUS_2D}" \
  --radius-1d "${RADIUS_1D}" \
  --grid-n "${GRID_N}" \
  --slice-n "${SLICE_N}" \
  --eval-batch-size "${EVAL_BS}" \
  --smooth-sigma-2d "${SMOOTH_2D}" \
  --smooth-sigma-1d "${SMOOTH_1D}"

echo "=== [Fig3 Sharp] DONE $(date -Iseconds) ==="
echo "  1. Side-by-side comparison : ${OUT_DIR}/comparison_fig3_sharp.png"
echo "  2. Per-model sharp Fig. 3  : ${OUT_DIR}/fig3_sharp_*.png"
echo "  3. Per-model raw Fig. 3    : ${OUT_DIR}/fig3_raw_*.png"
echo "  4. Summary table           : ${OUT_DIR}/fig3_sharp_summary.md"
