#!/usr/bin/env bash
# Multi-GPU resumable runner for Module 3 2x2 component ablations:
#   - Full_uniform: complete cross-response pair graph + uniform edge average (w/o Part 2)
#   - Sampled_deg:  sampled deduplicated pair graph + node-degree weighting  (w/o Part 1)
set -eo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
if [[ "${CONDA_DEFAULT_ENV:-}" != "wm" ]]; then
    for init in /app/wwx/miniconda3/etc/profile.d/conda.sh "$HOME/miniconda3/etc/profile.d/conda.sh"; do
        if [[ -f "$init" ]]; then
            source "$init"
            conda activate wm
            break
        fi
    done
fi
set -u
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export VLLM_USE_V1=0 TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export HF_DATASETS_OFFLINE="${HF_DATASETS_OFFLINE:-1}"
gpu="${1:?Usage: bash diagnostics/m3_rb/run_ablation.sh GPU [--run-id v1] [--methods Full_uniform Sampled_deg] [--ns 1 2 3] [--domains math dolly] [--handoff-gb 20] [--dry-run|--status|--check]}"
shift
exec python -u -m diagnostics.m3_rb.ablate_m3 --gpu "$gpu" "$@"
