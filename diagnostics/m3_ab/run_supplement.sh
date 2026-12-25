#!/usr/bin/env bash
# Focused Route A (Gain + Edge) n=1,3 validation sharing the v1 queue and controls.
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
gpu="${1:?Usage: bash diagnostics/m3_ab/run_supplement.sh GPU [--phase 1|2] [--handoff-gb 20] [--dry-run|--status|--check]}"
shift
exec python -u -m diagnostics.m3_ab.supplement --gpu "$gpu" "$@"
