#!/usr/bin/env bash
# ==============================================================================
# Isolated Utility & Downstream Benchmark Audit (Zero Impact on 50-Model Suite)
# ==============================================================================
# Built-in overnight protection via gpu_guard.py (enabled by default):
#   - Pre-flight VRAM wait: checks free VRAM before every GPU stage; sleeps
#     until enough VRAM is available instead of crashing on shared GPUs.
#   - Auto OOM retry: if another job jumps onto the GPU mid-run and triggers
#     CUDA OOM / vLLM memory profiling failure, sleeps 90s and retries (up to
#     60 times). MT-Bench / SQuAD / Soft-Win-Rate all resume from cache!
#
# Evaluates the 8 core models (Base + Clean SFT + Vanilla + Matched n=1/2/3 +
# TP + UP) across:
#   1. nll          : Stratified Clean NLL / Q1 NLL / EOS calibration (~2-3 min)
#   2. dolly_ppl    : Dolly-500 ROUGE-L, Seq-Rep-3, Severe-Rep %, Llama-3-8B PPL
#   3. lmeval_fast  : ARC-Challenge, TruthfulQA MC2, MMLU (0-shot, seed=42)
#   4. mt_bench     : MT-Bench 80x2 (local Qwen3-32B judge)
#   5. soft_win_rate: Dolly-500 Soft Win Rate vs sft_u_clean_s42 (Qwen3-32B)
#   6. squad        : SQuAD 1.1 0-shot EM / F1 (placed at end)
#   7. gsm8k        : GSM8K generation accuracy via lm_eval (placed at end)
#   8. summary      : Renders UTILITY_AUDIT_SUMMARY.md with Gain Retention %
#
# Usage on server (~/EasyGAD):
#   # Quick first pass (fast metrics first, ~15-25 min on 1 GPU):
#   HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 \
#     STAGES="nll dolly_ppl lmeval_fast summary" \
#     bash diagnostics/utility_audit/run_utility_audit.sh 0
#
#   # Judge pass (MT-Bench + Soft Win Rate vs sft_u_clean_s42):
#   #   Pass JUDGE_GPUS="0,1" if using 2x40GB cards, or "1" on 1x80GB card:
#   JUDGE_GPUS="0,1" STAGES="mt_bench soft_win_rate summary" \
#     bash diagnostics/utility_audit/run_utility_audit.sh 0
#
#   # Slow generative downstream pass (SQuAD + GSM8K):
#   HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 \
#     STAGES="squad gsm8k summary" \
#     bash diagnostics/utility_audit/run_utility_audit.sh 0
#
#   # Or run everything end-to-end unattended overnight:
#   JUDGE_GPUS="0,1" bash diagnostics/utility_audit/run_utility_audit.sh 0
# ==============================================================================
set -euo pipefail
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export VLLM_USE_V1=0

STUDENT_GPU="${1:-${CUDA_VISIBLE_DEVICES:-0}}"
JUDGE_GPUS="${JUDGE_GPUS:-${STUDENT_GPU}}"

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

resolve_first_dir() {
  for d in "$@"; do
    if [ -n "${d}" ] && [ -d "${d}" ]; then
      echo "${d}"
      return 0
    fi
  done
  echo "${1:-}"
}

BASE_MODEL="${BASE_MODEL:-$(resolve_first_dir /app/public_models/Qwen2.5-0.5B /shared/public_models/Qwen2.5-0.5B)}"
TEACHER_MODEL="${TEACHER_MODEL:-$(resolve_first_dir /app/public_models/Qwen2.5-14B-Instruct /shared/public_models/Qwen2.5-14B-Instruct)}"
PPL_MODEL="${PPL_MODEL:-$(resolve_first_dir /app/public_models/Llama-3-8B /shared/public_models/Llama-3-8B)}"
JUDGE_MODEL="${JUDGE_MODEL:-$(resolve_first_dir /app/public_models/Qwen3-32B /shared/public_models/Qwen3-32B)}"

STAGES="${STAGES:-nll dolly_ppl lmeval_fast mt_bench_gen mt_bench_judge soft_win_rate squad gsm8k summary}"
MODELS="${MODELS:-base_qwen25_05b sft_u_clean_s42 sft_u_vanilla_s42 wd_11_matched_b8_k1_s42 wd_11_matched_b16_k4_pool256_lr1.5e-6_s42 n2_matched_p2_b16_p1024_s42 n3_matched_p3_b16_p2048_s42 sft_u_tp_s42 sft_u_up_dipper_s42}"

AUDIT_DIR="${AUDIT_DIR:-diagnostics/results/utility_audit}"
OVERWRITE="${OVERWRITE:-0}"
SKIP_PPL="${SKIP_PPL:-0}"
LMEVAL_BS="${LMEVAL_BS:-16}"
LMEVAL_SEED="${LMEVAL_SEED:-42}"
GSM8K_FEWSHOT="${GSM8K_FEWSHOT:-0}"
GSM8K_BS="${GSM8K_BS:-16}"
DOLLY_GPU_UTIL="${DOLLY_GPU_UTIL:-0.35}"

# Overnight VRAM-wait & OOM-retry controls
OOM_MAX_RETRIES="${OOM_MAX_RETRIES:-60}"
OOM_WAIT_SEC="${OOM_WAIT_SEC:-90}"
VRAM_POLL_SEC="${VRAM_POLL_SEC:-60}"
DISABLE_VRAM_GUARD="${DISABLE_VRAM_GUARD:-0}"

mkdir -p "${AUDIT_DIR}"
LOG_FILE="${AUDIT_DIR}/run_utility_audit.log"
exec > >(tee -a "${LOG_FILE}") 2>&1

echo "============================================================================"
echo "[Utility Audit] Started $(date -Iseconds)"
echo "  STUDENT_GPU=${STUDENT_GPU} | JUDGE_GPUS=${JUDGE_GPUS}"
echo "  STAGES=${STAGES}"
echo "  MODELS=${MODELS}"
echo "  BASE_MODEL=${BASE_MODEL}"
echo "  PPL_MODEL=${PPL_MODEL} | JUDGE_MODEL=${JUDGE_MODEL}"
echo "  VRAM_GUARD=$((1 - DISABLE_VRAM_GUARD)) (retries=${OOM_MAX_RETRIES}, wait=${OOM_WAIT_SEC}s)"
echo "============================================================================"

has_stage() {
  local target="$1"
  for s in ${STAGES}; do
    if [ "${s}" = "${target}" ]; then
      return 0
    fi
  done
  return 1
}

run_gpu_guarded() {
  local gpus="$1"
  local min_total_gb="$2"
  shift 2
  local guard_flags=(
    --gpus "${gpus}"
    --min-total-gb "${min_total_gb}"
    --max-retries "${OOM_MAX_RETRIES}"
    --wait-sec "${OOM_WAIT_SEC}"
    --poll-sec "${VRAM_POLL_SEC}"
  )
  if [ "${DISABLE_VRAM_GUARD}" = "1" ]; then
    guard_flags+=(--no-vram-wait)
  fi
  python diagnostics/utility_audit/gpu_guard.py "${guard_flags[@]}" -- "$@"
}

resolve_model_path() {
  local m="$1"
  case "${m}" in
    base_qwen25_05b)
      echo "${BASE_MODEL}" ;;
    sft_u_*)
      echo "checkpoints/unified_sft/${m}/hf_model" ;;
    wd_11_*)
      echo "checkpoints/warmup_debias_matched/${m}/hf_model" ;;
    n2_*|n3_*)
      echo "checkpoints/warmup_debias_ngram/${m}/hf_model" ;;
    bl_*)
      echo "checkpoints/baselines/${m}/hf_model" ;;
    *)
      echo "${m}" ;;
  esac
}

find_existing_dolly_jsonl() {
  local m="$1"
  local candidates=(
    "${AUDIT_DIR}/dolly/${m}/${m}_dolly_test.jsonl"
    "diagnostics/results/unified_sft/${m}/dolly_quality/${m}_dolly_test.jsonl"
    "diagnostics/results/matched_distillation/${m}/dolly_quality/${m}_dolly_test.jsonl"
    "checkpoints/baselines/${m}/eval/${m}_dolly_test.jsonl"
  )
  if [ "${m}" = "base_qwen25_05b" ]; then
    candidates+=("wm_test/base_qwen2_5_0_5b_dolly15k_test_gamma0.5.jsonl")
  fi
  for c in "${candidates[@]}"; do
    if [ -f "${c}" ]; then
      echo "${c}"
      return 0
    fi
  done
  echo ""
}

run_lmeval_compat() {
  local ckpt="$1"
  local tasks="$2"
  local fewshot="$3"
  local bsz="$4"
  local out_dir="$5"
  local min_gb="$6"
  mkdir -p "${out_dir}"
  if [ "${OVERWRITE}" != "1" ] && find "${out_dir}" -name 'results_*.json' | grep -q .; then
    echo "--- [lm_eval SKIP] ${out_dir} exists ---"
    return 0
  fi
  run_gpu_guarded "${STUDENT_GPU}" "${min_gb}" python -c "
import sys
from transformers import PreTrainedModel
_orig_fp = PreTrainedModel.from_pretrained.__func__
@classmethod
def _compat_from_pretrained(cls, *a, **kw):
    if 'dtype' in kw and 'torch_dtype' not in kw:
        kw['torch_dtype'] = kw.pop('dtype')
    return _orig_fp(cls, *a, **kw)
PreTrainedModel.from_pretrained = _compat_from_pretrained
from lm_eval.__main__ import cli_evaluate
sys.exit(cli_evaluate())
" \
    --model hf \
    --model_args "pretrained=${ckpt},dtype=bfloat16,trust_remote_code=True" \
    --tasks "${tasks}" \
    --num_fewshot "${fewshot}" \
    --batch_size "${bsz}" \
    --seed "${LMEVAL_SEED},${LMEVAL_SEED},${LMEVAL_SEED},${LMEVAL_SEED}" \
    --output_path "${out_dir}"
}

# ------------------------------------------------------------------------------
# Stage 1: Stratified Clean NLL (with Base anchor)
# ------------------------------------------------------------------------------
if has_stage "nll"; then
  echo "=== [Stage 1] Stratified Clean NLL (Base + Clean SFT + Methods) ==="
  if [ "${OVERWRITE}" != "1" ] && [ -f "${AUDIT_DIR}/nll/stratified_nll_results.json" ]; then
    echo "--- [nll SKIP] ${AUDIT_DIR}/nll/stratified_nll_results.json exists ---"
  else
    NLL_ARGS=()
    for m in ${MODELS}; do
      CKPT="$(resolve_model_path "${m}")"
      if [ -f "${CKPT}/config.json" ]; then
        NLL_ARGS+=("${m}=${CKPT}")
      else
        echo "[WARN] Skipping missing checkpoint in NLL: ${m} -> ${CKPT}"
      fi
    done
    run_gpu_guarded "${STUDENT_GPU}" 4 python warmup_debias/11_matched_distillation/diag_stratified_nll.py \
      --models "${NLL_ARGS[@]}" \
      --batch-size 8 \
      --out-dir "${AUDIT_DIR}/nll"
  fi
fi

# ------------------------------------------------------------------------------
# Stage 2: Dolly-500 Generation (reusing existing JSONL) + ROUGE-L + Llama-3-8B PPL
# ------------------------------------------------------------------------------
if has_stage "dolly_ppl"; then
  echo "=== [Stage 2] Dolly-500 Quality + Llama-3-8B PPL ==="
  BASE_JSONL="wm_test/base_qwen2_5_0_5b_dolly15k_test_gamma0.5.jsonl"
  if [ ! -f "${BASE_JSONL}" ]; then
    BASE_JSONL="${AUDIT_DIR}/dolly/base_qwen25_05b/base_qwen25_05b_dolly_test.jsonl"
  fi
  for m in ${MODELS}; do
    CKPT="$(resolve_model_path "${m}")"
    if [ ! -f "${CKPT}/config.json" ]; then
      echo "[WARN] Skipping missing checkpoint in dolly_ppl: ${m} -> ${CKPT}"
      continue
    fi
    M_DIR="${AUDIT_DIR}/dolly/${m}"
    mkdir -p "${M_DIR}"
    OUT_JSONL="${M_DIR}/${m}_dolly_test.jsonl"
    OUT_MD="${M_DIR}/${m}_dolly_report.md"

    EXISTING_JSONL="$(find_existing_dolly_jsonl "${m}")"
    if [ -n "${EXISTING_JSONL}" ] && [ "${OVERWRITE}" != "1" ]; then
      if [ "${EXISTING_JSONL}" != "${OUT_JSONL}" ]; then
        ln -sf "$(realpath "${EXISTING_JSONL}")" "${OUT_JSONL}"
      fi
      echo "--- [dolly_ppl REUSE JSONL] ${m} <- ${EXISTING_JSONL} ---"
    else
      echo "--- [dolly_ppl GEN] ${m} ---"
      run_gpu_guarded "${STUDENT_GPU}" 16 python wm_test/generate_compare_score.py \
        --student-model "${CKPT}" \
        --base-model "${BASE_MODEL}" \
        --student-output "${OUT_JSONL}" \
        --base-output "${BASE_JSONL}" \
        --gamma 0.5 \
        --delta 3.0 \
        --gpu-memory-utilization "${DOLLY_GPU_UTIL}" \
        --overwrite \
        --skip-existing-base
    fi

    if [ ! -f "${OUT_MD}" ] || [ "${OVERWRITE}" = "1" ]; then
      # Reuse existing report if it already has Llama-3-8B PPL computed
      REUSE_MD=""
      for cand_md in \
        "diagnostics/results/unified_sft/${m}/dolly_quality/${m}_dolly_report.md" \
        "diagnostics/results/matched_distillation/${m}/dolly_quality/${m}_dolly_report.md"; do
        if [ -f "${cand_md}" ] && grep -q "固定参考模型 PPL" "${cand_md}"; then
          REUSE_MD="${cand_md}"
          break
        fi
      done
      if [ -n "${REUSE_MD}" ] && [ "${OVERWRITE}" != "1" ]; then
        ln -sf "$(realpath "${REUSE_MD}")" "${OUT_MD}"
        echo "--- [dolly_ppl REUSE REPORT+PPL] ${m} <- ${REUSE_MD} ---"
      else
        PPL_FLAGS=()
        PPL_MIN_GB=20
        if [ "${SKIP_PPL}" = "1" ] || [ ! -d "${PPL_MODEL}" ]; then
          echo "[WARN] Llama-3-8B PPL skipped (SKIP_PPL=${SKIP_PPL}, PPL_MODEL=${PPL_MODEL})"
          PPL_FLAGS+=(--no-ppl)
          PPL_MIN_GB=0
        else
          PPL_FLAGS+=(--ppl-model "${PPL_MODEL}" --ppl-generation-tokenizer "${BASE_MODEL}")
        fi
        SCORE_INPUT_JSONL="${OUT_JSONL}"
        if head -n 1 "${OUT_JSONL}" | grep -q '"label"[[:space:]]*:[[:space:]]*"clean"'; then
          SCORE_INPUT_JSONL="${M_DIR}/${m}_dolly_test_kgwlabel.jsonl"
          python -c "
import json, sys
src, dst = sys.argv[1], sys.argv[2]
with open(src, 'r', encoding='utf-8') as fin, open(dst, 'w', encoding='utf-8') as fout:
    for line in fin:
        if not line.strip():
            continue
        row = json.loads(line)
        row['label'] = 'kgw'
        row['is_watermarked'] = True
        fout.write(json.dumps(row, ensure_ascii=False) + '\n')
" "${OUT_JSONL}" "${SCORE_INPUT_JSONL}"
        fi
        echo "--- [dolly_ppl SCORE] ${m} ---"
        run_gpu_guarded "${STUDENT_GPU}" "${PPL_MIN_GB}" python wm_test/evaluate_compare_metrics.py \
          --kgw-file "${SCORE_INPUT_JSONL}" \
          --clean-file "${BASE_JSONL}" \
          --tokenizer "${TEACHER_MODEL}" \
          --output "${OUT_MD}" \
          "${PPL_FLAGS[@]}"
      fi
    else
      echo "--- [dolly_ppl SCORE SKIP] ${OUT_MD} exists ---"
    fi
  done
fi

# ------------------------------------------------------------------------------
# Stage 3: Fast lm-eval Increment (ARC-Challenge, TruthfulQA MC2, MMLU)
# ------------------------------------------------------------------------------
if has_stage "lmeval_fast"; then
  echo "=== [Stage 3] lm-eval Fast Increment (arc_challenge, truthfulqa_mc2, mmlu) ==="
  for m in ${MODELS}; do
    CKPT="$(resolve_model_path "${m}")"
    if [ ! -f "${CKPT}/config.json" ]; then
      echo "[WARN] Skipping missing checkpoint in lmeval_fast: ${m} -> ${CKPT}"
      continue
    fi
    echo "--- [lmeval_fast] ${m} ---"
    run_lmeval_compat "${CKPT}" "arc_challenge,truthfulqa_mc2,mmlu" 0 "${LMEVAL_BS}" "${AUDIT_DIR}/lmeval_fast/${m}" 5
  done
fi

# ------------------------------------------------------------------------------
# Stage 4a: MT-Bench Student Generation (0.5B, ~4 GiB VRAM)
# ------------------------------------------------------------------------------
if has_stage "mt_bench_gen" || has_stage "mt_bench"; then
  echo "=== [Stage 4a] MT-Bench Student Generation (GPU ${STUDENT_GPU}) ==="
  if [ ! -f "down/MT-Bench/data/source_manifest.json" ]; then
    python down/MT-Bench/run_mt_bench.py --prepare-data
  fi
  for m in ${MODELS}; do
    CKPT="$(resolve_model_path "${m}")"
    if [ ! -f "${CKPT}/config.json" ]; then
      echo "[WARN] Skipping missing checkpoint in mt_bench_gen: ${m} -> ${CKPT}"
      continue
    fi
    echo "--- [MT-Bench Generate] ${m} ---"
    run_gpu_guarded "${STUDENT_GPU}" 4 python down/MT-Bench/run_mt_bench.py \
      --generate-only \
      --model-path "${CKPT}" \
      --result-name "${m}" \
      --judge-model-path "${JUDGE_MODEL}"
  done
fi

# ------------------------------------------------------------------------------
# Stage 4b: MT-Bench Local Judge (Qwen3-32B, ~68 GiB VRAM)
# ------------------------------------------------------------------------------
if has_stage "mt_bench_judge" || has_stage "mt_bench"; then
  echo "=== [Stage 4b] MT-Bench Local Qwen3-32B Judge (GPU ${JUDGE_GPUS}) ==="
  # Auto-recover from abrupt server crashes: drop truncated half-written JSONL lines & dead-PID locks
  python -c '
import glob, json, os, shutil
for lf in glob.glob("down/MT-Bench/results/**/.running.lock", recursive=True):
    try:
        pid = int(open(lf).read().strip() or "0")
        if pid <= 0 or not os.path.exists("/proc/%d" % pid):
            os.remove(lf)
            print("[MT-Bench Clean] Removed stale lock:", lf)
    except Exception:
        pass
for jf in glob.glob("down/MT-Bench/results/**/judge*.jsonl", recursive=True):
    lines = open(jf, "r", encoding="utf-8", errors="replace").read().splitlines()
    good, bad = [], 0
    for l in lines:
        if not l.strip():
            continue
        try:
            json.loads(l)
            good.append(l)
        except Exception:
            bad += 1
    if bad > 0:
        shutil.copy2(jf, jf + ".crash.bak")
        with open(jf, "w", encoding="utf-8") as f:
            f.write("\n".join(good) + ("\n" if good else ""))
        print("[MT-Bench Clean] Trimmed %d truncated crash line(s) from %s (kept %d valid)" % (bad, jf, len(good)))
'
  for m in ${MODELS}; do
    CKPT="$(resolve_model_path "${m}")"
    if [ ! -f "${CKPT}/config.json" ]; then
      continue
    fi
    DONE_TURNS="$(python -c '
import sys
from pathlib import Path
from diagnostics.utility_audit.summarize_utility_audit import parse_mt_bench_for_model
r = parse_mt_bench_for_model(Path("down/MT-Bench/results"), sys.argv[1])
print(r.get("scored_turns") or 0)
' "${m}" 2>/dev/null || echo 0)"
    if [ "${OVERWRITE}" != "1" ] && [ "${DONE_TURNS}" -ge 160 ] 2>/dev/null; then
      echo "--- [MT-Bench Judge SKIP] ${m} already has ${DONE_TURNS}/160 turns ---"
      continue
    fi
    echo "--- [MT-Bench Judge] ${m} (cached=${DONE_TURNS}/160) ---"
    if ! run_gpu_guarded "${JUDGE_GPUS}" 68 python down/MT-Bench/run_mt_bench.py \
      --judge-only \
      --model-path "${CKPT}" \
      --result-name "${m}" \
      --judge-model-path "${JUDGE_MODEL}"; then
      echo "[WARN] MT-Bench judge exited non-zero for ${m} (likely 1+ strict [[rating]] parse miss in judge_errors.jsonl); cached turns preserved, continuing to next model..."
    fi
  done
fi

# ------------------------------------------------------------------------------
# Stage 5: Dolly-500 Soft Win Rate vs sft_u_clean_s42 (Qwen3-32B symmetric judge)
# ------------------------------------------------------------------------------
if has_stage "soft_win_rate"; then
  echo "=== [Stage 5] Soft Win Rate vs sft_u_clean_s42 (GPU ${JUDGE_GPUS}) ==="
  REF_JSONL="$(find_existing_dolly_jsonl "sft_u_clean_s42")"
  if [ -z "${REF_JSONL}" ] || [ ! -f "${REF_JSONL}" ]; then
    echo "[ERROR] Missing sft_u_clean_s42 Dolly-500 JSONL. Run STAGES='dolly_ppl' first." >&2
    exit 1
  fi
  SWR_CACHE="${AUDIT_DIR}/soft_win_rate/cache"
  SWR_HIST="${AUDIT_DIR}/soft_win_rate/history.md"
  mkdir -p "${SWR_CACHE}"

  for m in ${MODELS}; do
    if [ "${m}" = "sft_u_clean_s42" ]; then
      echo "--- [Soft Win Rate SKIP] ${m} is the fixed reference (50.0% by definition) ---"
      continue
    fi
    IN_JSONL="$(find_existing_dolly_jsonl "${m}")"
    if [ -z "${IN_JSONL}" ] || [ ! -f "${IN_JSONL}" ]; then
      echo "[WARN] Missing Dolly-500 JSONL for ${m}; run STAGES='dolly_ppl' first."
      continue
    fi
    echo "--- [Soft Win Rate] ${m} vs sft_u_clean_s42 ---"
    (
      unset VLLM_USE_V1
      run_gpu_guarded "${JUDGE_GPUS}" 68 python soft-win-rate/run_soft_win_rate.py \
        --input-file "${IN_JSONL}" \
        --reference-file "${REF_JSONL}" \
        --results-dir "${SWR_CACHE}" \
        --history-file "${SWR_HIST}" \
        --judge-model-path "${JUDGE_MODEL}"
    )
  done
fi

# ------------------------------------------------------------------------------
# Stage 6: SQuAD 1.1 0-shot EM / F1 (placed at end)
# ------------------------------------------------------------------------------
if has_stage "squad"; then
  echo "=== [Stage 6] SQuAD 1.1 (0-shot EM / F1) ==="
  if [ ! -f "down/SQuAD/data/dev-v1.1.json" ]; then
    python down/SQuAD/run_squad.py --prepare-data
  fi
  for m in ${MODELS}; do
    CKPT="$(resolve_model_path "${m}")"
    if [ ! -f "${CKPT}/config.json" ]; then
      echo "[WARN] Skipping missing checkpoint in squad: ${m} -> ${CKPT}"
      continue
    fi
    echo "--- [SQuAD 0-shot] ${m} ---"
    run_gpu_guarded "${STUDENT_GPU}" 4 python down/SQuAD/run_squad.py \
      --model-path "${CKPT}" \
      --result-name "${m}"
  done
fi

# ------------------------------------------------------------------------------
# Stage 7: GSM8K via lm_eval (placed at end)
# ------------------------------------------------------------------------------
if has_stage "gsm8k"; then
  echo "=== [Stage 7] GSM8K (fewshot=${GSM8K_FEWSHOT}) ==="
  for m in ${MODELS}; do
    CKPT="$(resolve_model_path "${m}")"
    if [ ! -f "${CKPT}/config.json" ]; then
      echo "[WARN] Skipping missing checkpoint in gsm8k: ${m} -> ${CKPT}"
      continue
    fi
    echo "--- [GSM8K] ${m} ---"
    run_lmeval_compat "${CKPT}" "gsm8k" "${GSM8K_FEWSHOT}" "${GSM8K_BS}" "${AUDIT_DIR}/lmeval_gsm8k/${m}" 5
  done
fi

# ------------------------------------------------------------------------------
# Stage 8: Summary Table + Distillation Gain Retention %
# ------------------------------------------------------------------------------
if has_stage "summary"; then
  echo "=== [Stage 8] Rendering Utility Audit Summary ==="
  # shellcheck disable=SC2086
  python diagnostics/utility_audit/summarize_utility_audit.py \
    --audit-dir "${AUDIT_DIR}" \
    --models ${MODELS}
fi

echo "============================================================================"
echo "[Utility Audit] Finished $(date -Iseconds)"
echo "  Summary: ${AUDIT_DIR}/UTILITY_AUDIT_SUMMARY.md"
echo "============================================================================"
