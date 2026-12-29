#!/usr/bin/env bash
# Stage 2: Fill remaining Table 25/23 Dolly slots (n=1 legacy OW, SQuAD, MT-Bench, Win vs Clean)
# for `RB_wo_M1` checkpoints produced by `run_wo_m1.sh`.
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
role="${1:?Usage: bash diagnostics/m3_rb/run_wo_m1_table23.sh small|judge GPU_IDS [--vllm-util 0.25] [--dry-run|--status|--summary-only]}"
gpus="${2:?Usage: bash diagnostics/m3_rb/run_wo_m1_table23.sh small|judge GPU_IDS [--vllm-util 0.25] [--dry-run|--status|--summary-only]}"
shift 2
exec python -u -m diagnostics.m3_rb.fill_wo_m1_table23 --role "$role" --gpus "$gpus" "$@"
