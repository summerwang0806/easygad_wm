#!/usr/bin/env bash
# ==============================================================================
# Experiment 0: Protocol Alignment & WN Sign-Fix Refresh (No Retraining)
# ==============================================================================
# Note: `clean_warmup_control` has ALREADY completed all evaluations in the
# canonical repo (`wm_basin/results/` & `baselines/results/lm_eval_all/`):
#   - WM-Basin 100x450: TPR@10/5/1% = 0/0/0%, Rank = 110/200 (p=0.550, z=-0.16)
#   - Sander'24 BB    : TPR@5/1/0.1% = 6.0/0.0/0.0%, z=+0.30 (-log10p=0.42)
#   - Open-Weight WB  : Orig z=+0.43 (0.47), Train z=+1.89 (1.53)
#   - Unified Basin   : R_2D=8.42 / R_1D=11.23, Center z=+0.16 (0.36)
#   - lm_eval Table 9 : Avg4=60.43, LAMBADA=51.29
# Therefore Exp 0 skips redundant Clean-Warmup re-evaluation by default
# (set RERUN_CLEAN_WARMUP=1 only if you explicitly want to re-run it), and runs:
#   1. (~1 min GPU) Refresh Open-Weight white-box ONLY for `wn_delta3_warmup_s2.5`
#      and `wn_delta3_gad_s2.5` after the WN subtraction sign fix (`commit bb88aee`).
#   2. (~1 min CPU) Homologous-origin displacement audit with explicit SFT `task_ctrl`.
#   3. (CPU) Summarize all Exp 0 references + fixed WN + Worst-Case Detector column
#      into diagnostics/results/exp0/exp0_summary.{json,md}.
#
# Usage:
#   CUDA_VISIBLE_DEVICES=0 bash diagnostics/exp0_protocol_baseline/run.sh
# ==============================================================================
set -euo pipefail
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export VLLM_USE_V1=0

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${REPO_DIR}"

if [ -f "/app/wwx/miniconda3/etc/profile.d/conda.sh" ]; then
  # shellcheck disable=SC1091
  source "/app/wwx/miniconda3/etc/profile.d/conda.sh"
  conda activate wm
fi

WORK_DIR="${WORK_DIR:-wm_basin_work}"
OUT_DIR="${OUT_DIR:-diagnostics/results/exp0}"
SUSPECTS_SUBDIR="${SUSPECTS_SUBDIR:-suspects_mw100_diag}"
RERUN_CLEAN_WARMUP="${RERUN_CLEAN_WARMUP:-0}"
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.50}"
EVAL_BS="${EVAL_BS:-16}"
GRAD_BS="${GRAD_BS:-6}"
RADIUS_2D="${RADIUS_2D:-8.422735}"
RADIUS_1D="${RADIUS_1D:-11.230313}"
SEED="${SEED:-42}"
LMEVAL_FEWSHOT="${LMEVAL_FEWSHOT:-0}"
LMEVAL_BS="${LMEVAL_BS:-16}"
LMEVAL_SEED="${LMEVAL_SEED:-42}"

mkdir -p "${OUT_DIR}"
LOG_FILE="${OUT_DIR}/run.log"
exec > >(tee -a "${LOG_FILE}") 2>&1

echo "=== [Exp 0] Started $(date -Iseconds) | GPU=${CUDA_VISIBLE_DEVICES:-<all>} ==="
echo "  WORK_DIR=${WORK_DIR} OUT_DIR=${OUT_DIR} RERUN_CLEAN_WARMUP=${RERUN_CLEAN_WARMUP}"
echo "  RADIUS_2D=${RADIUS_2D} RADIUS_1D=${RADIUS_1D} SEED=${SEED}"

if [ "${RERUN_CLEAN_WARMUP}" = "1" ]; then
  echo "--- [Exp 0.1] Re-evaluating clean_warmup_control (explicitly requested) ---"
  python diagnostics/common/eval_suite.py \
    --model-name clean_warmup_control \
    --group clean_warmup_control \
    --seed "${SEED}" \
    --work-dir "${WORK_DIR}" \
    --suspects-subdir "${SUSPECTS_SUBDIR}" \
    --out-dir "${OUT_DIR}" \
    --ref-model-name kgw_delta3_warmup \
    --task-ctrl-name clean_warmup_control \
    --radius-2d "${RADIUS_2D}" \
    --radius-1d "${RADIUS_1D}" \
    --gpu-memory-utilization "${GPU_MEM_UTIL}" \
    --eval-batch-size "${EVAL_BS}" \
    --grad-batch-size "${GRAD_BS}" \
    --lmeval-fewshot "${LMEVAL_FEWSHOT}" \
    --lmeval-batch-size "${LMEVAL_BS}" \
    --lmeval-seed "${LMEVAL_SEED}" \
    --run-all-detectors \
    --run-displacement \
    --run-basin-scan \
    --run-dolly-quality \
    --run-lmeval
else
  echo "--- [Exp 0.1] Skipping clean_warmup_control GPU re-eval (already completed in wm_basin/results/) ---"
fi

echo "--- [Exp 0.2] Refreshing Open-Weight white-box for WN models after sign-bug fix (~1 min) ---"
for WN_MODEL in wn_delta3_warmup_s2.5 wn_delta3_gad_s2.5; do
  python diagnostics/common/eval_suite.py \
    --model-name "${WN_MODEL}" \
    --group "${WN_MODEL}_ow_signfix" \
    --seed "${SEED}" \
    --work-dir "${WORK_DIR}" \
    --out-dir "${OUT_DIR}" \
    --eval-batch-size "${EVAL_BS}" \
    --run-open-weight
done

echo "--- [Exp 0.3] Homologous-origin displacement audit (CPU, SFT task_ctrl=clean_warmup_control) ---"
python diagnostics/exp0_protocol_baseline/homologous_displacement.py \
  --out-dir "${OUT_DIR}" \
  --radius-2d "${RADIUS_2D}" \
  --radius-1d "${RADIUS_1D}"

echo "--- [Exp 0.4] Summarizing Exp 0 results (read-only Clean-Warmup + references + fixed WN) ---"
python diagnostics/common/summarize.py \
  --input-dir "${OUT_DIR}" \
  --out-prefix "${OUT_DIR}/exp0_summary" \
  --title "Experiment 0: Clean-Warmup Baseline, WN Sign-Fix Refresh & Unified Protocol Summary" \
  --include-refs \
    base_qwen25_05b \
    clean_warmup_control \
    clean_gad_control \
    kgw_delta3_warmup \
    up_dipper_delta3_warmup \
    tp_delta3_warmup \
    wd_d3f_01_vanilla \
    bl_b4_a1.0_delta3_sft \
    bl_sira_p25_delta3_sft \
    wd_r3_dual_conf_reg \
  --note "**Clean-Warmup Status**: Reused completed results from \`wm_basin/results/\` & \`baselines/results/lm_eval_all/\` (read-only, zero redundant GPU re-run)." \
  --note "**WN Sign-Bug Audit**: \`wn_delta3_warmup_s2.5\` and \`wn_delta3_gad_s2.5\` Open-Weight rows here use the fixed subtraction sign (\`commit bb88aee\`); original \`wm_basin/results/open_weight_summary.*\` left untouched." \
  --note "**Homologous Displacement Report**: see \`${OUT_DIR}/homologous_displacement.md\`."

echo "=== [Exp 0] DONE $(date -Iseconds) -> ${OUT_DIR}/exp0_summary.md ==="
