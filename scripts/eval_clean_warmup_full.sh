#!/usr/bin/env bash
# GPU-agnostic full evaluation for Clean-Warmup (Tables 2, 3, 4, 6, 7).
# Memory requirement: ~5-8 GB VRAM (0.5B model).
#
# Usage (choose GPU via CUDA_VISIBLE_DEVICES at runtime):
#   CUDA_VISIBLE_DEVICES=5 bash scripts/eval_clean_warmup_full.sh [GPU_MEM_UTIL=0.25] [EVAL_BS=12]
set -euo pipefail
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

GPU_MEM_UTIL="${1:-0.25}"
EVAL_BS="${2:-12}"
GRAD_BS="${3:-3}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_DIR}"

if [ -f "/app/wwx/miniconda3/etc/profile.d/conda.sh" ]; then
  # shellcheck disable=SC1091
  source "/app/wwx/miniconda3/etc/profile.d/conda.sh"
  conda activate wm
fi

CKPT="$(python -c "
import importlib.util
spec = importlib.util.spec_from_file_location('m11', 'wm_basin/11_plot_watermark_basins.py')
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
print(mod.resolve_checkpoint_path(mod.DEFAULT_MODELS['clean_warmup_control']['path']))
")"

if [ ! -d "${CKPT}" ]; then
  echo "[ERROR] Clean-Warmup checkpoint not found: ${CKPT}" >&2
  exit 1
fi

echo "============================================================================"
echo "[Clean-Warmup 1/6] WM-Basin 100x450 Black-Box Audit (util=${GPU_MEM_UTIL})"
echo "  CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-<all>} | CKPT=${CKPT}"
echo "============================================================================"
python wm_basin/09_audit_multi_window.py \
  --work-dir wm_basin_work \
  --windows-dir wm_basin_work/pools/audit_windows_100x450 \
  --suspects-subdir suspects_mw100 \
  --suspect-name clean_warmup_control \
  --suspect-model "${CKPT}" \
  --gpu-memory-utilization "${GPU_MEM_UTIL}" \
  --batch-size "${GRAD_BS}" \
  --gen-chunk-windows 10

echo "=== [Clean-Warmup 2/6] Refresh mw100_summary ==="
python wm_basin/07_summarize_results.py --work-dir wm_basin_work

echo "=== [Clean-Warmup 3/6] Sander '24 Black-Box Audit (updates bb_sander24_summary) ==="
python wm_basin/12_eval_bb_sander24.py --work-dir wm_basin_work --out-dir wm_basin/results

echo "=== [Clean-Warmup 4/6] Open-Weight White-Box Audit (merges into open_weight_summary) ==="
python wm_basin/13_eval_open_weight.py \
  --work-dir wm_basin_work \
  --models clean_warmup_control \
  --batch-size "${EVAL_BS}" \
  --out-dir wm_basin/results \
  --merge-existing

echo "=== [Clean-Warmup 5/6] Matched-Origin Weight Displacement (CPU) ==="
python wm_basin/14_eval_matched_displacement.py --out-dir wm_basin/results

echo "=== [Clean-Warmup 6/6] Unified-Radius Own-Axis Basin (R_2D=±8.42, R_1D=±11.23) ==="
python wm_basin/11_plot_watermark_basins.py \
  --work-dir wm_basin_work \
  --own-axis \
  --invert-z \
  --fixed-radius-2d 8.422735 \
  --fixed-radius-1d 11.230313 \
  --grid-n 29 \
  --slice-n 81 \
  --eval-batch-size "${EVAL_BS}" \
  --cache-subdir basin_grids_unified_r842 \
  --out-dir wm_basin/results/basin_plots_unified_r842_clean_warmup \
  --models clean_warmup_control kgw_delta3_gad

echo "=== ALL CLEAN-WARMUP EVALUATIONS DONE! ==="
