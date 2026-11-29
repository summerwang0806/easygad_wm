#!/usr/bin/env bash
# Step 0 Preflight: Environment check + 5-min Curvature Diagnostic + 2-step Smoke Test
# Run this FIRST on GPU 0 before submitting the overnight 3-GPU run.
set -euo pipefail
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

GPU_ID="${1:-0}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${REPO_DIR}"

if [ -f "/app/wwx/miniconda3/etc/profile.d/conda.sh" ]; then
  # shellcheck disable=SC1091
  source "/app/wwx/miniconda3/etc/profile.d/conda.sh"
  conda activate wm
fi

echo "=== [Preflight 1/3] Checking paths ==="
TRAIN_FILE="data/dolly15k_qwen2_5_14b_kgw_gamma0.5_delta3_newtrain.parquet"
ls -lh "${TRAIN_FILE}"
ls -d /app/public_models/Qwen2.5-0.5B /shared/public_models/Qwen2.5-0.5B 2>/dev/null || true
ls -d wm_basin_work/pools/audit_windows_100x450 || echo "[WARN] wm_basin_work/pools/audit_windows_100x450 not found yet"

echo ""
echo "=== [Preflight 2/3] Running Step 0 Curvature & Gradient Alignment Diagnostic (GPU ${GPU_ID}) ==="
CUDA_VISIBLE_DEVICES="${GPU_ID}" python warmup_debias/00_diag_curvature/run_curvature_diag.py \
  --train-file "${TRAIN_FILE}" \
  --output-dir warmup_debias/00_diag_curvature/results \
  --num-samples 64 \
  --batch-size 4

echo ""
echo "=== [Preflight 2/3] Curvature Diagnostic Summary ==="
cat warmup_debias/00_diag_curvature/results/curvature_diag.md

echo ""
echo "=== [Preflight 3/3] 2-Step Smoke Test (Vanilla + Cross-Loss SAM) on GPU ${GPU_ID} ==="
SMOKE_DIR="warmup_debias/_smoke_tmp"
rm -rf "${SMOKE_DIR}"

CUDA_VISIBLE_DEVICES="${GPU_ID}" python warmup_debias/01_vanilla_sft_ctrl/train.py \
  --train-file "${TRAIN_FILE}" \
  --output-dir "${SMOKE_DIR}/vanilla" \
  --max-samples 32 --max-steps 2 --log-every 1

CUDA_VISIBLE_DEVICES="${GPU_ID}" python warmup_debias/04_cross_loss_sam/train.py \
  --train-file "${TRAIN_FILE}" \
  --output-dir "${SMOKE_DIR}/xsam" \
  --max-samples 32 --max-steps 2 --log-every 1

rm -rf "${SMOKE_DIR}"
echo ""
echo "=== PREFLIGHT PASSED! Safe to launch: nohup bash warmup_debias/scripts/run_overnight_3gpu.sh > warmup_debias/overnight_master.log 2>&1 & ==="
