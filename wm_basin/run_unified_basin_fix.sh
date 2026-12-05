#!/usr/bin/env bash
# Unified Basin & Matched-Origin Displacement Fix (ICML 2027 Table 3).
#
# Stage 1 (CPU, ~2 min):
#   14_eval_matched_displacement.py -> wm_basin/results/matched_displacement_summary.{md,json}
#   Decomposes every method strictly relative to its homologous undefended origin:
#     - verl SFT & Post-distillation (UP-W / TP-W / WN-SFT / NPO / Prune / GAD) -> Ref = SeqKD
#     - fp32 Warmup SFT stack (B4 / SIRA / Ours / Ablations)                   -> Ref = Vanilla SFT
#     - verl GAD variants (UP-GAD / TP-GAD / WN-GAD)                           -> Ref = KGW-GAD
#
# Stage 2 (GPU, ~25-35 min on 1 GPU):
#   11_plot_watermark_basins.py --own-axis --invert-z
#     --fixed-radius-2d 8.422735 --fixed-radius-1d 11.230313 --grid-n 29 --slice-n 81
#   Unifies ALL delta3 + warmup_debias models onto the exact same absolute L2 scan radii
#   (R_2D = ±8.42, R_1D = ±11.23, full 1D span = 22.46) matching the existing Batch-1 GAD plots,
#   and reuses the 5 already-exact Batch-1 delta3 .npz caches if present.
#
# Usage:
#   bash wm_basin/run_unified_basin_fix.sh [GPU_ID] [EVAL_BATCH_SIZE]
# Example:
#   bash wm_basin/run_unified_basin_fix.sh 0 24
set -euo pipefail
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

GPU_ID="${1:-0}"
EVAL_BS="${2:-24}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_DIR}"

if [ -f "/app/wwx/miniconda3/etc/profile.d/conda.sh" ]; then
  # shellcheck disable=SC1091
  source "/app/wwx/miniconda3/etc/profile.d/conda.sh"
  conda activate wm
fi

echo "============================================================================"
echo "[Stage 1/2] Matched-Origin Weight-Space Displacement (CPU)"
echo "============================================================================"
python wm_basin/14_eval_matched_displacement.py --out-dir wm_basin/results

echo "============================================================================"
echo "[Stage 2/2] Unified-Radius Own-Axis Watermark Basins (GPU=${GPU_ID}, R_2D=±8.42, R_1D=±11.23)"
echo "============================================================================"
SRC_CACHE="wm_basin_work/basin_grids_own_axis"
DST_CACHE="wm_basin_work/basin_grids_unified_r842"
mkdir -p "${DST_CACHE}"

# Reuse the 5 Batch-1 delta3 caches that were already computed at R_2D=8.422735, R_1D=11.230313 (29x29 / 81)
for m in kgw_delta3_gad up_dipper_delta3_gad tp_delta3_gad wn_delta3_gad_s2.5 clean_gad_control; do
  if [ -f "${SRC_CACHE}/delta3__${m}.npz" ] && [ ! -f "${DST_CACHE}/delta3__${m}.npz" ]; then
    cp -v "${SRC_CACHE}/delta3__${m}.npz" "${DST_CACHE}/delta3__${m}.npz"
  fi
done

MODELS=(
  base_qwen25_05b
  clean_gad_control
  kgw_delta3_warmup
  up_dipper_delta3_warmup
  tp_delta3_warmup
  bl_b4_a1.0_delta3_sft
  bl_sira_p25_delta3_sft
  bl_label_smoothing_eps0.1_delta3
  bl_npo_s200_b0.1_delta3_warmup
  bl_prune_10pct_delta3_warmup
  bl_prune_20pct_delta3_warmup
  kgw_delta3_gad
  up_dipper_delta3_gad
  tp_delta3_gad
  wn_delta3_gad_s2.5
  wd_d3f_01_vanilla
  wd_r3_dual_conf_reg
  wd_r3_abl_pure_conf_reg
  wd_r3_abl_no_bias_gate
  wd_r3_abl_no_u_gate
  wd_r3_dual_adaptive_poe
)

CUDA_VISIBLE_DEVICES="${GPU_ID}" python wm_basin/11_plot_watermark_basins.py \
  --work-dir wm_basin_work \
  --own-axis \
  --invert-z \
  --fixed-radius-2d 8.422735 \
  --fixed-radius-1d 11.230313 \
  --grid-n 29 \
  --slice-n 81 \
  --eval-batch-size "${EVAL_BS}" \
  --cache-subdir basin_grids_unified_r842 \
  --out-dir wm_basin/results/basin_plots_unified_r842 \
  --models "${MODELS[@]}"

echo "============================================================================"
echo "ALL DONE! Outputs:"
echo "  - wm_basin/results/matched_displacement_summary.md (.json)"
echo "  - wm_basin/results/basin_plots_unified_r842/basin_geometry_summary.md (.json)"
echo "============================================================================"
