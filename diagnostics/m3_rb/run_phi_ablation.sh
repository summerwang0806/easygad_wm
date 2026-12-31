#!/usr/bin/env bash
# Multi-GPU resumable runner for Module 2 margin-loss phi(Delta) ablations:
#   - Phi_sigmoid   : 2 * sigmoid(-Delta)    [non-convex, bounded, slope-matched at Delta=0]
#   - Phi_hinge_m1  : max(0, 1 - Delta)      [convex, non-smooth, canonical hard margin m=1]
#   - Phi_hinge_m4  : max(0, 4 - Delta)      [convex, non-smooth, logit-scale hard margin m=4]
#   - Phi_probit    : -log Phi(Delta)        [convex, smooth, strictly proper Gaussian link]
# Compared read-only against finalized RB_cross (Logistic: log(1 + exp(-Delta))).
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
gpu="${1:?Usage: bash diagnostics/m3_rb/run_phi_ablation.sh GPU [--run-id v1] [--methods Phi_sigmoid Phi_hinge_m1 Phi_hinge_m4 Phi_probit] [--ns 1] [--domains dolly math] [--with-basin-eval] [--dry-run|--summary-only]}"
shift
exec python -u -m diagnostics.m3_rb.ablate_phi --gpu "$gpu" "$@"
