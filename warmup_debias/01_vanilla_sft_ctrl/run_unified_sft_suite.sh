#!/usr/bin/env bash
# ==============================================================================
# Unified Pure-PyTorch fp32 SFT Suite (Exact Global Token-Mean, T=1.0)
# ==============================================================================
# Unifies ALL SFT references, in-distillation baselines, and post-distillation
# baselines onto ONE strictly matched training protocol:
#   fp32 master + bf16 compute | T=1.0 standard CE | exact global token-mean
#   (batch_size=8, micro_batch_size=2) | lr=1e-6 | grad_clip=0.2 |
#   3% warmup + constant LR | 1 epoch | seed=42
#
# Replaces all legacy `verl` (`logits / 0.8`, `critic_warmup=10`) and `sep.`
# SFT rows in Tables 2, 3, 5, 7, 8, 9:
#   - clean   : sft_u_clean_s42     (replaces verl Clean-Warmup)
#   - vanilla : sft_u_vanilla_s42   (replaces verl SeqKD & biased Vanilla)
#   - up      : sft_u_up_dipper_s42 (replaces verl UP DIPPER)
#   - tp      : sft_u_tp_s42        (replaces verl TP Warmup)
#   - ls      : sft_u_ls01_s42      (replaces sep. Label Smoothing eps=0.1)
#   - post    : sft_u_prune10_s42, sft_u_prune20_s42, sft_u_npo_s42
#               (re-anchored strictly on top of unified `sft_u_vanilla_s42`)
#   - reeval_matched : aligns already-trained `wd_11_matched_b8_k1_s42` &
#                      `randctrl` displacement + basin geometry to new unified
#                      `(sft_u_vanilla_s42, sft_u_clean_s42)` axes (~3 min).
#
# By default (`EVAL_MODE=fast`), skips pseudoreplicated 100x450 multi-window
# audits and runs ALL strictly valid single-model pillars:
#   1. Single-model WM-Basin audit (`06_gen_and_score_suspect.py`, ~2 min/model)
#   2. Open-Weight white-box (`orig.` 512 + `train` 1,600)
#   3. Homologous displacement + unified-radius 2D/1D basin scan
#   4. Dolly-500 KGW stats + ROUGE-L + Rep-3 + Llama-3-8B PPL
#   5. 0-shot lm-evaluation-harness (offline cache, zero HF retry stalls)
#
# Modes (1st arg; GPU ID is 2nd arg):
#   train_refs     : Train ONLY Clean-SFT + Vanilla-SFT (~30 min)
#   refs           : Train + Eval `clean` and `vanilla`
#   clean|vanilla|up|tp|ls : Train + Eval a single model
#   baselines      : Train + Eval `up` + `tp` + `ls`
#   post           : Run + Eval `prune10` + `prune20` + `npo` on `vanilla`
#   reeval_matched : Recompute displacement + basin for Matched & RandCtrl
#   all            : `refs` + `baselines` + `post` + `reeval_matched` + summary
#
# Usage (direct foreground, auto-logged via tee):
#   # Single GPU sequential (~2.5h total for all 8 unified SFT models):
#   bash warmup_debias/01_vanilla_sft_ctrl/run_unified_sft_suite.sh all 2
#
#   # 2 GPUs parallel (fastest):
#   bash warmup_debias/01_vanilla_sft_ctrl/run_unified_sft_suite.sh train_refs 2
#   # Then in 2 terminals:
#   bash warmup_debias/01_vanilla_sft_ctrl/run_unified_sft_suite.sh refs 2
#   bash warmup_debias/01_vanilla_sft_ctrl/run_unified_sft_suite.sh baselines 3
#   # Finally (~25 min):
#   bash warmup_debias/01_vanilla_sft_ctrl/run_unified_sft_suite.sh post 2
#   bash warmup_debias/01_vanilla_sft_ctrl/run_unified_sft_suite.sh reeval_matched 2
# ==============================================================================
set -euo pipefail
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export VLLM_USE_V1=0

HF_OFFLINE="${HF_OFFLINE:-1}"
if [ "${HF_OFFLINE}" = "1" ]; then
  export HF_HUB_OFFLINE=1
  export HF_DATASETS_OFFLINE=1
  export TRANSFORMERS_OFFLINE=1
fi

MODE="${1:-all}"
if [ $# -ge 2 ] && [ -n "${2:-}" ]; then
  export CUDA_VISIBLE_DEVICES="$2"
elif [ -z "${CUDA_VISIBLE_DEVICES:-}" ]; then
  export CUDA_VISIBLE_DEVICES="2"
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${REPO_DIR}"

if [ -f "/app/wwx/miniconda3/etc/profile.d/conda.sh" ]; then
  # shellcheck disable=SC1091
  source "/app/wwx/miniconda3/etc/profile.d/conda.sh"
  conda activate wm
elif [ -f "${HOME}/miniconda3/etc/profile.d/conda.sh" ]; then
  # shellcheck disable=SC1091
  source "${HOME}/miniconda3/etc/profile.d/conda.sh"
  conda activate wm
fi

# Dataset paths (Qwen2.5-14B Dolly-15k KGW gamma=0.5, delta=3.0)
DATA_CLEAN="${DATA_CLEAN:-data/dolly15k_qwen2_5_14b_clean_train.parquet}"
DATA_VANILLA="${DATA_VANILLA:-data/dolly15k_qwen2_5_14b_kgw_gamma0.5_delta3_newtrain.parquet}"
DATA_UP="${DATA_UP:-data/dolly15k_qwen2_5_14b_kgw_gamma0.5_delta3_up_dipper_newtrain.parquet}"
DATA_TP="${DATA_TP:-data/tp_warmup_dolly15k_qwen2_5_14b_kgw_gamma0.5_delta3_student_newtrain_strength2.5.parquet}"

# Isolated directories (never overwrites legacy canonical results)
WORK_DIR="${WORK_DIR:-wm_basin_work}"
SUSPECTS_SUBDIR="${SUSPECTS_SUBDIR:-suspects_mw100_unified}"
BASIN_CACHE_SUBDIR="${BASIN_CACHE_SUBDIR:-basin_grids_unified_r842}"
BASIN_GROUP_TAG="${BASIN_GROUP_TAG:-unified_delta3}"
CKPT_ROOT="${CKPT_ROOT:-checkpoints/unified_sft}"
MATCHED_CKPT_ROOT="${MATCHED_CKPT_ROOT:-checkpoints/warmup_debias_matched}"
MATCHED_OUT_DIR="${MATCHED_OUT_DIR:-diagnostics/results/matched_distillation}"
OUT_DIR="${OUT_DIR:-diagnostics/results/unified_sft}"

# Unified training hyperparameters
SEED="${SEED:-42}"
BATCH_SIZE="${BATCH_SIZE:-8}"
MICRO_BS="${MICRO_BS:-2}"
LR="${LR:-1e-6}"
EPOCHS="${EPOCHS:-1}"
WARMUP_RATIO="${WARMUP_RATIO:-0.03}"
LR_SCHEDULE="${LR_SCHEDULE:-constant}"
WEIGHT_DECAY="${WEIGHT_DECAY:-0.01}"
GRAD_CLIP="${GRAD_CLIP:-0.2}"

# Evaluation knobs (default fast = no 100x450 pseudoreplication; runs 2-min single-model WM-Basin)
EVAL_MODE="${EVAL_MODE:-fast}"
RUN_SINGLE_WM="${RUN_SINGLE_WM:-1}"
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.35}"
GRAD_BS="${GRAD_BS:-4}"
EVAL_BS="${EVAL_BS:-16}"
RADIUS_2D="${RADIUS_2D:-8.422735}"
RADIUS_1D="${RADIUS_1D:-11.230313}"
LMEVAL_FEWSHOT="${LMEVAL_FEWSHOT:-0}"
LMEVAL_BS="${LMEVAL_BS:-16}"
LMEVAL_SEED="${LMEVAL_SEED:-42}"
OVERWRITE_TRAIN="${OVERWRITE_TRAIN:-0}"
OVERWRITE_EVAL="${OVERWRITE_EVAL:-0}"
SKIP_PPL="${SKIP_PPL:-0}"

CLEAN_NAME="sft_u_clean_s${SEED}"
VANILLA_NAME="sft_u_vanilla_s${SEED}"
UP_NAME="sft_u_up_dipper_s${SEED}"
TP_NAME="sft_u_tp_s${SEED}"
LS_NAME="sft_u_ls01_s${SEED}"
PRUNE10_NAME="sft_u_prune10_s${SEED}"
PRUNE20_NAME="sft_u_prune20_s${SEED}"
NPO_NAME="sft_u_npo_s${SEED}"

CLEAN_HF="${CKPT_ROOT}/${CLEAN_NAME}/hf_model"
VANILLA_HF="${CKPT_ROOT}/${VANILLA_NAME}/hf_model"

mkdir -p "${CKPT_ROOT}" "${OUT_DIR}"
LOG_FILE="${OUT_DIR}/run_${MODE}_${EVAL_MODE}_gpu${CUDA_VISIBLE_DEVICES}.log"
exec > >(tee -a "${LOG_FILE}") 2>&1

echo "============================================================================"
echo "[Unified SFT Suite] MODE=${MODE} | EVAL_MODE=${EVAL_MODE} | GPU=${CUDA_VISIBLE_DEVICES} | $(date -Iseconds)"
echo "  HF_OFFLINE=${HF_OFFLINE} | RUN_SINGLE_WM=${RUN_SINGLE_WM} | SEED=${SEED}"
echo "  CKPT_ROOT=${CKPT_ROOT} | OUT_DIR=${OUT_DIR}"
echo "============================================================================"

echo "--- [Stage 0] CPU Self-Test (exact global_token_mean equivalence) ---"
python warmup_debias/01_vanilla_sft_ctrl/train.py --self-test

train_one() {
  local MODEL_NAME="$1"
  local TRAIN_FILE="$2"
  local LABEL_SMOOTHING="${3:-0.0}"
  local RUN_DIR="${CKPT_ROOT}/${MODEL_NAME}"
  local HF_DIR="${RUN_DIR}/hf_model"

  if [ ! -f "${TRAIN_FILE}" ]; then
    echo "[ERROR] Missing training parquet: ${TRAIN_FILE}" >&2
    exit 1
  fi

  if [ -f "${HF_DIR}/config.json" ] && [ "${OVERWRITE_TRAIN}" != "1" ]; then
    echo "--- [SKIP TRAIN] ${MODEL_NAME} already exists -> ${HF_DIR} ---"
    return 0
  fi

  echo "--- [TRAIN] ${MODEL_NAME} | data=${TRAIN_FILE} | ls=${LABEL_SMOOTHING} ---"
  python warmup_debias/01_vanilla_sft_ctrl/train.py \
    --train-file "${TRAIN_FILE}" \
    --output-dir "${RUN_DIR}" \
    --epochs "${EPOCHS}" \
    --batch-size "${BATCH_SIZE}" \
    --micro-batch-size "${MICRO_BS}" \
    --lr "${LR}" \
    --weight-decay "${WEIGHT_DECAY}" \
    --grad-clip "${GRAD_CLIP}" \
    --warmup-ratio "${WARMUP_RATIO}" \
    --lr-schedule "${LR_SCHEDULE}" \
    --loss-agg global_token_mean \
    --label-smoothing "${LABEL_SMOOTHING}" \
    --seed "${SEED}"
}

ensure_ref_ckpts() {
  if [ ! -f "${CLEAN_HF}/config.json" ] || [ ! -f "${VANILLA_HF}/config.json" ]; then
    echo "[INFO] Unified reference checkpoints missing; training Clean-SFT and Vanilla-SFT first..."
    train_one "${CLEAN_NAME}" "${DATA_CLEAN}" "0.0"
    train_one "${VANILLA_NAME}" "${DATA_VANILLA}" "0.0"
  fi
}

build_prune_one() {
  local MODEL_NAME="$1"
  local RATIO="$2"
  local RUN_DIR="${CKPT_ROOT}/${MODEL_NAME}"
  local HF_DIR="${RUN_DIR}/hf_model"
  ensure_ref_ckpts
  if [ -f "${HF_DIR}/config.json" ] && [ "${OVERWRITE_TRAIN}" != "1" ]; then
    echo "--- [SKIP PRUNE] ${MODEL_NAME} already exists -> ${HF_DIR} ---"
    return 0
  fi
  echo "--- [PRUNE ${RATIO}] ${MODEL_NAME} on top of ${VANILLA_HF} ---"
  python baselines/unstructured_pruning/prune.py \
    --warmup-model "${VANILLA_HF}" \
    --output-dir "${RUN_DIR}" \
    --prune-ratio "${RATIO}" \
    --scope layer
}

build_npo() {
  local RUN_DIR="${CKPT_ROOT}/${NPO_NAME}"
  local HF_DIR="${RUN_DIR}/hf_model"
  ensure_ref_ckpts
  if [ -f "${HF_DIR}/config.json" ] && [ "${OVERWRITE_TRAIN}" != "1" ]; then
    echo "--- [SKIP NPO] ${NPO_NAME} already exists -> ${HF_DIR} ---"
    return 0
  fi
  echo "--- [NPO] ${NPO_NAME} on top of ${VANILLA_HF} ---"
  python baselines/npo/train.py \
    --warmup-model "${VANILLA_HF}" \
    --forget-file "${DATA_VANILLA}" \
    --output-dir "${RUN_DIR}" \
    --max-steps 200 \
    --beta 0.1 \
    --lr 1e-6 \
    --batch-size "${BATCH_SIZE}" \
    --micro-batch-size "${MICRO_BS}" \
    --seed "${SEED}"
}

run_single_wm_basin() {
  local MODEL_NAME="$1"
  local HF_DIR="$2"
  local SCORE_OUT="${OUT_DIR}/${MODEL_NAME}/single_wm_basin.json"
  if [ "${RUN_SINGLE_WM}" != "1" ]; then
    return 0
  fi
  if [ -f "${SCORE_OUT}" ] && [ "${OVERWRITE_EVAL}" != "1" ]; then
    echo "--- [SKIP SINGLE WM-BASIN] ${MODEL_NAME} already scored -> ${SCORE_OUT} ---"
    return 0
  fi
  local TEST_POOL="${WORK_DIR}/pools/X_test_ext.jsonl"
  if [ ! -f "${TEST_POOL}" ]; then
    TEST_POOL="${WORK_DIR}/pools/X_test.jsonl"
  fi
  if [ ! -f "${TEST_POOL}" ]; then
    echo "[WARN] No test pool found under ${WORK_DIR}/pools; skipping single-model WM-Basin."
    return 0
  fi
  echo "--- [SINGLE WM-BASIN (~2m)] ${MODEL_NAME} on ${TEST_POOL} ---"
  python wm_basin/06_gen_and_score_suspect.py \
    --work-dir "${WORK_DIR}" \
    --suspect-name "unified_${MODEL_NAME}" \
    --suspect-model "${HF_DIR}" \
    --test-pool "${TEST_POOL}" \
    --num-samples-per-prompt 4 \
    --gpu-memory-utilization "${GPU_MEM_UTIL}" \
    --batch-size "${GRAD_BS}" \
    --seed "${SEED}"
  mkdir -p "${OUT_DIR}/${MODEL_NAME}"
  cp -f "${WORK_DIR}/suspects/unified_${MODEL_NAME}/score.json" "${SCORE_OUT}"
}

eval_one() {
  local MODEL_NAME="$1"
  local GROUP_NAME="$2"
  local HF_DIR="${CKPT_ROOT}/${MODEL_NAME}/hf_model"

  ensure_ref_ckpts
  if [ ! -f "${HF_DIR}/config.json" ]; then
    echo "[ERROR] Missing trained checkpoint for eval: ${HF_DIR}" >&2
    exit 1
  fi

  mkdir -p "${OUT_DIR}/${MODEL_NAME}"
  if [ -f "${CKPT_ROOT}/${MODEL_NAME}/train_summary.json" ]; then
    cp -f "${CKPT_ROOT}/${MODEL_NAME}/train_summary.json" "${OUT_DIR}/${MODEL_NAME}/train_summary.json"
  fi

  local STAGE_FLAGS=()
  if [ "${EVAL_MODE}" = "full" ]; then
    STAGE_FLAGS+=(--run-all-detectors)
  elif [ "${EVAL_MODE}" = "fast" ]; then
    STAGE_FLAGS+=(--run-open-weight)
  else
    echo "[ERROR] Unknown EVAL_MODE='${EVAL_MODE}' (expected: fast | full)" >&2
    exit 1
  fi
  STAGE_FLAGS+=(--run-displacement --run-basin-scan --run-dolly-quality --run-lmeval)
  [ "${SKIP_PPL}" = "1" ] && STAGE_FLAGS+=(--skip-ppl)
  [ "${OVERWRITE_EVAL}" = "1" ] && STAGE_FLAGS+=(--overwrite)

  echo "--- [EVAL:${EVAL_MODE}] ${MODEL_NAME} (refs: vanilla=${VANILLA_NAME}, clean=${CLEAN_NAME}) ---"
  python diagnostics/common/eval_suite.py \
    --model-name "${MODEL_NAME}" \
    --model-path "${HF_DIR}" \
    --group "${GROUP_NAME}" \
    --seed "${SEED}" \
    --work-dir "${WORK_DIR}" \
    --suspects-subdir "${SUSPECTS_SUBDIR}" \
    --basin-cache-subdir "${BASIN_CACHE_SUBDIR}" \
    --basin-group-tag "${BASIN_GROUP_TAG}" \
    --out-dir "${OUT_DIR}" \
    --ref-model-name "${VANILLA_NAME}" \
    --ref-model-path "${VANILLA_HF}" \
    --task-ctrl-name "${CLEAN_NAME}" \
    --task-ctrl-path "${CLEAN_HF}" \
    --radius-2d "${RADIUS_2D}" \
    --radius-1d "${RADIUS_1D}" \
    --gpu-memory-utilization "${GPU_MEM_UTIL}" \
    --eval-batch-size "${EVAL_BS}" \
    --grad-batch-size "${GRAD_BS}" \
    --lmeval-fewshot "${LMEVAL_FEWSHOT}" \
    --lmeval-batch-size "${LMEVAL_BS}" \
    --lmeval-seed "${LMEVAL_SEED}" \
    "${STAGE_FLAGS[@]}"

  run_single_wm_basin "${MODEL_NAME}" "${HF_DIR}"
}

reeval_matched_axes() {
  ensure_ref_ckpts
  for M_PAIR in \
    "wd_11_matched_b8_k1_s${SEED}:wd_11_matched_b8_k1" \
    "wd_11_matched_b8_k1_randctrl_s${SEED}:wd_11_matched_b8_k1_randctrl"; do
    local M_NAME="${M_PAIR%%:*}"
    local M_GROUP="${M_PAIR##*:}"
    local M_HF="${MATCHED_CKPT_ROOT}/${M_NAME}/hf_model"
    local SRC_REC="${MATCHED_OUT_DIR}/${M_NAME}/eval_record.json"
    local DST_DIR="${OUT_DIR}/${M_NAME}"
    local DST_REC="${DST_DIR}/eval_record.json"

    if [ ! -f "${M_HF}/config.json" ]; then
      echo "--- [SKIP reeval_matched] Checkpoint not found: ${M_HF} ---"
      continue
    fi

    mkdir -p "${DST_DIR}"
    if [ -f "${SRC_REC}" ]; then
      python -c "
import json, pathlib
src = pathlib.Path('${SRC_REC}')
dst = pathlib.Path('${DST_REC}')
doc = json.loads(src.read_text(encoding='utf-8'))
doc.pop('displacement', None)
doc.pop('basin_geometry', None)
dst.write_text(json.dumps(doc, indent=2, ensure_ascii=False), encoding='utf-8')
"
      echo "--- [REEVAL AXES] ${M_NAME} -> copied intrinsic pillars, recomputing displacement & basin ---"
    fi

    python diagnostics/common/eval_suite.py \
      --model-name "${M_NAME}" \
      --model-path "${M_HF}" \
      --group "${M_GROUP}" \
      --seed "${SEED}" \
      --work-dir "${WORK_DIR}" \
      --suspects-subdir "${SUSPECTS_SUBDIR}" \
      --basin-cache-subdir "${BASIN_CACHE_SUBDIR}" \
      --basin-group-tag "${BASIN_GROUP_TAG}" \
      --out-dir "${OUT_DIR}" \
      --ref-model-name "${VANILLA_NAME}" \
      --ref-model-path "${VANILLA_HF}" \
      --task-ctrl-name "${CLEAN_NAME}" \
      --task-ctrl-path "${CLEAN_HF}" \
      --radius-2d "${RADIUS_2D}" \
      --radius-1d "${RADIUS_1D}" \
      --gpu-memory-utilization "${GPU_MEM_UTIL}" \
      --eval-batch-size "${EVAL_BS}" \
      --grad-batch-size "${GRAD_BS}" \
      --run-displacement \
      --run-basin-scan

    run_single_wm_basin "${M_NAME}" "${M_HF}"
  done
}

refresh_summary() {
  echo "--- Refreshing unified SFT summary table ---"
  python diagnostics/common/summarize.py \
    --input-dir "${OUT_DIR}" \
    --out-prefix "${OUT_DIR}/unified_sft_summary" \
    --title "Unified Pure-PyTorch fp32 SFT Suite (Global Token-Mean, T=1.0)" \
    --include-refs \
      base_qwen25_05b \
      wd_r3_dual_conf_reg
}

case "${MODE}" in
  train_refs)
    train_one "${CLEAN_NAME}" "${DATA_CLEAN}" "0.0"
    train_one "${VANILLA_NAME}" "${DATA_VANILLA}" "0.0"
    ;;
  clean)
    train_one "${CLEAN_NAME}" "${DATA_CLEAN}" "0.0"
    eval_one "${CLEAN_NAME}" "sft_u_clean"
    refresh_summary
    ;;
  vanilla)
    train_one "${VANILLA_NAME}" "${DATA_VANILLA}" "0.0"
    eval_one "${VANILLA_NAME}" "sft_u_vanilla"
    refresh_summary
    ;;
  refs)
    train_one "${CLEAN_NAME}" "${DATA_CLEAN}" "0.0"
    train_one "${VANILLA_NAME}" "${DATA_VANILLA}" "0.0"
    eval_one "${CLEAN_NAME}" "sft_u_clean"
    eval_one "${VANILLA_NAME}" "sft_u_vanilla"
    refresh_summary
    ;;
  up)
    train_one "${UP_NAME}" "${DATA_UP}" "0.0"
    eval_one "${UP_NAME}" "sft_u_up_dipper"
    refresh_summary
    ;;
  tp)
    train_one "${TP_NAME}" "${DATA_TP}" "0.0"
    eval_one "${TP_NAME}" "sft_u_tp"
    refresh_summary
    ;;
  ls)
    train_one "${LS_NAME}" "${DATA_VANILLA}" "0.1"
    eval_one "${LS_NAME}" "sft_u_ls01"
    refresh_summary
    ;;
  baselines)
    train_one "${UP_NAME}" "${DATA_UP}" "0.0"
    eval_one "${UP_NAME}" "sft_u_up_dipper"
    train_one "${TP_NAME}" "${DATA_TP}" "0.0"
    eval_one "${TP_NAME}" "sft_u_tp"
    train_one "${LS_NAME}" "${DATA_VANILLA}" "0.1"
    eval_one "${LS_NAME}" "sft_u_ls01"
    refresh_summary
    ;;
  post)
    build_prune_one "${PRUNE10_NAME}" "0.10"
    eval_one "${PRUNE10_NAME}" "sft_u_prune10"
    build_prune_one "${PRUNE20_NAME}" "0.20"
    eval_one "${PRUNE20_NAME}" "sft_u_prune20"
    build_npo
    eval_one "${NPO_NAME}" "sft_u_npo"
    refresh_summary
    ;;
  reeval_matched)
    reeval_matched_axes
    refresh_summary
    ;;
  all)
    train_one "${CLEAN_NAME}" "${DATA_CLEAN}" "0.0"
    train_one "${VANILLA_NAME}" "${DATA_VANILLA}" "0.0"
    eval_one "${CLEAN_NAME}" "sft_u_clean"
    eval_one "${VANILLA_NAME}" "sft_u_vanilla"
    train_one "${UP_NAME}" "${DATA_UP}" "0.0"
    eval_one "${UP_NAME}" "sft_u_up_dipper"
    train_one "${TP_NAME}" "${DATA_TP}" "0.0"
    eval_one "${TP_NAME}" "sft_u_tp"
    train_one "${LS_NAME}" "${DATA_VANILLA}" "0.1"
    eval_one "${LS_NAME}" "sft_u_ls01"
    build_prune_one "${PRUNE10_NAME}" "0.10"
    eval_one "${PRUNE10_NAME}" "sft_u_prune10"
    build_prune_one "${PRUNE20_NAME}" "0.20"
    eval_one "${PRUNE20_NAME}" "sft_u_prune20"
    build_npo
    eval_one "${NPO_NAME}" "sft_u_npo"
    reeval_matched_axes
    refresh_summary
    ;;
  *)
    echo "[ERROR] Unknown mode '${MODE}'. Expected: train_refs | clean | vanilla | refs | up | tp | ls | baselines | post | reeval_matched | all" >&2
    exit 1
    ;;
esac

echo "============================================================================"
echo "[Unified SFT Suite] DONE MODE=${MODE} EVAL_MODE=${EVAL_MODE} $(date -Iseconds)"
echo "  Summary table : ${OUT_DIR}/unified_sft_summary.md"
echo "============================================================================"
