#!/usr/bin/env bash
set -euo pipefail
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# Default 3-GPU high-speed layout matched to server idle capacity:
#   GPU_FREE (default 2, 40GB empty):  wn_delta3_gad_s2.5       (util=0.65)
#   GPU_BIG  (default 1, 80GB 62G free): wn_delta6_gad_s4.0     (util=0.22)
#                                      + wn_delta3_warmup_s2.5  (util=0.22, staggered by 60s)
#   GPU_PLOT (default 4, 40GB 13G free): 11_plot_watermark_basins.py --own-axis (~4.5GB VRAM, ~3min)
GPU_FREE="${1:-2}"
GPU_BIG="${2:-1}"
GPU_PLOT="${3:-4}"
UTIL_FREE="${4:-0.65}"
UTIL_BIG="${5:-0.22}"
STAGGER_SEC="${6:-60}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_DIR}"

if [ -f "/app/wwx/miniconda3/etc/profile.d/conda.sh" ]; then
  # shellcheck disable=SC1091
  source "/app/wwx/miniconda3/etc/profile.d/conda.sh"
  conda activate wm
fi

echo "=== [Launch] 3-GPU Parallel WN Suite ==="
echo "  GPU ${GPU_FREE} (util=${UTIL_FREE}): wn_delta3_gad_s2.5 (black-box 100x450)"
echo "  GPU ${GPU_BIG}  (util=${UTIL_BIG}, slot 1): wn_delta6_gad_s4.0 (black-box 100x450)"
echo "  GPU ${GPU_BIG}  (util=${UTIL_BIG}, slot 2, +${STAGGER_SEC}s): wn_delta3_warmup_s2.5 (black-box 100x450)"
echo "  GPU ${GPU_PLOT} (eval_bs=12): own-axis 3D/1D Watermark Basin plots (reusing cached KGW/UP/TP/Clean)"

# 1) GPU_FREE (GPU 2): wn_delta3_gad_s2.5
CUDA_VISIBLE_DEVICES="${GPU_FREE}" python wm_basin/09_audit_multi_window.py \
  --work-dir wm_basin_work \
  --windows-dir wm_basin_work/pools/audit_windows_100x450 \
  --suspects-subdir suspects_mw100 \
  --suspect-name wn_delta3_gad_s2.5 \
  --suspect-model /app/wwx/EasyGAD/checkpoints/te_old_st_Qwen2.5-0.5B_gamma0.5_delta3_new/gad/global_step_1813/actor/huggingface \
  --wn-rules wn/acl_rules_gad_Qwen2.5-0.5B_gamma0.5_delta3_fp32.json \
  --wn-strength 2.5 \
  --gpu-memory-utilization "${UTIL_FREE}" \
  --batch-size 6 \
  --gen-chunk-windows 10 &
PID_D3_GAD=$!

# 2) GPU_BIG Slot 1 (GPU 1): wn_delta6_gad_s4.0
CUDA_VISIBLE_DEVICES="${GPU_BIG}" python wm_basin/09_audit_multi_window.py \
  --work-dir wm_basin_work \
  --windows-dir wm_basin_work/pools/audit_windows_100x450 \
  --suspects-subdir suspects_mw100 \
  --suspect-name wn_delta6_gad_s4.0 \
  --suspect-model /app/wwx/EasyGAD/checkpoints/kgwwarmup_kgwgad_gamma0.5_delta6/gad/global_step_1813/actor/huggingface \
  --wn-rules wn/acl_rules_tp_gad_Qwen2.5-0.5B_gamma0.5_delta6_fp32.json \
  --wn-strength 4.0 \
  --gpu-memory-utilization "${UTIL_BIG}" \
  --batch-size 6 \
  --gen-chunk-windows 10 &
PID_D6_GAD=$!

# 3) GPU_BIG Slot 2 (GPU 1, staggered to avoid vLLM memory-profiling collision): wn_delta3_warmup_s2.5
(
  set -e
  echo "[GPU ${GPU_BIG} slot 2] Waiting ${STAGGER_SEC}s for slot 1 vLLM init to settle..."
  sleep "${STAGGER_SEC}"
  CUDA_VISIBLE_DEVICES="${GPU_BIG}" python wm_basin/09_audit_multi_window.py \
    --work-dir wm_basin_work \
    --windows-dir wm_basin_work/pools/audit_windows_100x450 \
    --suspects-subdir suspects_mw100 \
    --suspect-name wn_delta3_warmup_s2.5 \
    --suspect-model /app/wwx/EasyGAD/checkpoints/te_old_st_Qwen2.5-0.5B_gamma0.5_delta3_new/warmup/global_step_1813/actor/huggingface \
    --wn-rules wn/acl_rules_tp_warmup_Qwen2.5-0.5B_gamma0.5_delta3_fp32.json \
    --wn-strength 2.5 \
    --gpu-memory-utilization "${UTIL_BIG}" \
    --batch-size 6 \
    --gen-chunk-windows 10
) &
PID_D3_WARMUP=$!

# 4) GPU_PLOT (GPU 4, pure PyTorch ~4.5GB VRAM): own-axis 3D/1D Basin plots
PLOT_OK=1
CUDA_VISIBLE_DEVICES="${GPU_PLOT}" python wm_basin/11_plot_watermark_basins.py \
  --work-dir wm_basin_work \
  --own-axis \
  --cache-subdir basin_grids_own_axis \
  --out-dir wm_basin/results/basin_plots_own_axis \
  --models kgw_delta6_gad up_dipper_delta6_warmup tp_delta6_gad wn_delta6_gad_s4.0 kgw_delta3_gad up_dipper_delta3_gad tp_delta3_gad wn_delta3_gad_s2.5 clean_gad_control \
  --radius-mult-2d 6.0 \
  --radius-mult-1d 8.0 \
  --grid-n 29 \
  --slice-n 81 \
  --eval-batch-size 12 &
PID_PLOT=$!

wait "${PID_D3_GAD}"
if ! wait "${PID_PLOT}"; then
  echo "[WARN] Plot job on GPU ${GPU_PLOT} failed (likely co-tenant VRAM); retrying on freed GPU ${GPU_FREE}..."
  PLOT_OK=0
fi

wait "${PID_D6_GAD}" "${PID_D3_WARMUP}"

if [ "${PLOT_OK}" -eq 0 ]; then
  CUDA_VISIBLE_DEVICES="${GPU_FREE}" python wm_basin/11_plot_watermark_basins.py \
    --work-dir wm_basin_work \
    --own-axis \
    --cache-subdir basin_grids_own_axis \
    --out-dir wm_basin/results/basin_plots_own_axis \
    --models kgw_delta6_gad up_dipper_delta6_warmup tp_delta6_gad wn_delta6_gad_s4.0 kgw_delta3_gad up_dipper_delta3_gad tp_delta3_gad wn_delta3_gad_s2.5 clean_gad_control \
    --radius-mult-2d 6.0 \
    --radius-mult-1d 8.0 \
    --grid-n 29 \
    --slice-n 81 \
    --eval-batch-size 16
fi

echo "=== [Finalize] Summarizing & pushing WN black-box + own-axis basin plot results ==="
python wm_basin/07_summarize_results.py --work-dir wm_basin_work
git add wm_basin/results/
git commit -m "add 3 WN baselines (black-box 100x450 + own-axis 3D/1D basin plots)" || true
git push
echo "=== ALL WN JOBS DONE ==="
