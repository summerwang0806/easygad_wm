#!/usr/bin/env bash
# Overnight multi-GPU runner for filling all remaining Paper Tables (1-6, 14, 15, 20, 21, 23).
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
role="${1:?Usage: bash diagnostics/m3_rb/run_paper_tables.sh small|judge GPU_IDS [--dry-run|--status|--summary-only]}"
gpus="${2:?Usage: bash diagnostics/m3_rb/run_paper_tables.sh small|judge GPU_IDS [--dry-run|--status|--summary-only]}"
shift 2
exec python -u -m diagnostics.m3_rb.fill_paper_tables --role "$role" --gpus "$gpus" "$@"
