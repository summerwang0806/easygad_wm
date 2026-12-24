#!/usr/bin/env bash
# One Linux process per physical GPU, shared queue on the same filesystem.
set -eo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
if [[ "${CONDA_DEFAULT_ENV:-}" != "wm" ]]; then
    for conda_init in /app/wwx/miniconda3/etc/profile.d/conda.sh "$HOME/miniconda3/etc/profile.d/conda.sh"; do
        if [[ -f "$conda_init" ]]; then
            source "$conda_init"
            conda activate wm
            break
        fi
    done
fi
set -u
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export VLLM_USE_V1=0 TOKENIZERS_PARALLELISM=false
gpu="${1:?Usage: bash diagnostics/m3_auto/run.sh GPU [--check | --dry-run | --until 1 | --squad]}"
shift
exec python -u -m diagnostics.m3_auto.search --gpu "$gpu" "$@"
