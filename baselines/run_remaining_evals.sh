#!/usr/bin/env bash
# Batch-run remaining ICML table evaluations for the 6 new baselines on 1 GPU (e.g. GPU 2, 80GB):
#   Stage 1 (Table 2 right): White-box weight-space geometry (11_plot_watermark_basins.py --own-axis --invert-z)
#   Stage 2 (Table 3 right): Qwen3-32B Soft-Win-Rate vs. Clean-GAD (soft-win-rate/run_soft_win_rate.py)
#   Stage 3 (Table 4):       lm-evaluation-harness (ARC-Easy, HellaSwag, PIQA, BoolQ, LAMBADA)
#
# Usage:
#   bash baselines/run_remaining_evals.sh [GPU_ID]
# Example:
#   bash baselines/run_remaining_evals.sh 2
set -euo pipefail
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

GPU_ID="${1:-2}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_DIR}"

if [ -f "/app/wwx/miniconda3/etc/profile.d/conda.sh" ]; then
  # shellcheck disable=SC1091
  source "/app/wwx/miniconda3/etc/profile.d/conda.sh"
  conda activate wm
fi

MODELS=(
  bl_b4_a1.0_delta3_sft
  bl_sira_p25_delta3_sft
  bl_label_smoothing_eps0.1_delta3
  bl_npo_s200_b0.1_delta3_warmup
  bl_prune_10pct_delta3_warmup
  bl_prune_20pct_delta3_warmup
)

echo "============================================================================"
echo "[Stage 1/3] White-Box Watermark Basin Geometry (Table 2 right) on GPU ${GPU_ID}"
echo "============================================================================"
CUDA_VISIBLE_DEVICES="${GPU_ID}" python wm_basin/11_plot_watermark_basins.py \
  --own-axis --invert-z \
  --models "${MODELS[@]}" \
  --cache-subdir basin_grids_baselines_own \
  --out-dir wm_basin/results/basin_plots_baselines_own

echo "============================================================================"
echo "[Stage 2/3] Qwen3-32B Soft-Win-Rate vs. Clean-GAD (Table 3 right) on GPU ${GPU_ID}"
echo "============================================================================"
for m in "${MODELS[@]}"; do
  JSONL="checkpoints/baselines/${m}/eval/${m}_dolly_test.jsonl"
  if [ -f "${JSONL}" ]; then
    echo "--- Soft-Win-Rate: ${m} ---"
    CUDA_VISIBLE_DEVICES="${GPU_ID}" python soft-win-rate/run_soft_win_rate.py --input-file "${JSONL}"
  else
    echo "[WARN] Missing Dolly JSONL for ${m}: ${JSONL}"
  fi
done

echo "============================================================================"
echo "[Stage 3/3] lm-evaluation-harness Downstream Benchmarks (Table 4) on GPU ${GPU_ID}"
echo "============================================================================"
if command -v lm_eval >/dev/null 2>&1; then
  LM_OUT="checkpoints/baselines/lm_eval_results"
  mkdir -p "${LM_OUT}"
  for m in "${MODELS[@]}"; do
    CKPT="checkpoints/baselines/${m}/hf_model"
    echo "--- lm_eval: ${m} ---"
    CUDA_VISIBLE_DEVICES="${GPU_ID}" lm_eval \
      --model hf \
      --model_args "pretrained=${CKPT},dtype=bfloat16,trust_remote_code=True" \
      --tasks arc_easy,hellaswag,piqa,boolq,lambada_openai \
      --batch_size auto \
      --output_path "${LM_OUT}/${m}"
  done
else
  echo "[INFO] lm_eval CLI not found in current conda env; skipping Stage 3."
fi

echo "=== ALL REMAINING BASELINE EVALUATIONS COMPLETE! ==="
