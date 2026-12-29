#!/usr/bin/env bash
# Stage 1: Train & evaluate M2+M3 without M1 (`RB_wo_M1`) across Dolly & Math (n=1,2,3).
# Produces complete Table 16 (Math) and Stage-1 Table 25/23 (Dolly) metrics.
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
gpu="${1:?Usage: bash diagnostics/m3_rb/run_wo_m1.sh GPU [--run-id v1] [--methods RB_wo_M1] [--ns 1 2 3] [--domains dolly math] [--handoff-gb 12] [--train-gb 18] [--eval-gb 14] [--vllm-gb 10] [--dry-run|--status|--check]}"
shift
exec python -u -m diagnostics.m3_rb.ablate_wo_m1 --gpu "$gpu" "$@"
