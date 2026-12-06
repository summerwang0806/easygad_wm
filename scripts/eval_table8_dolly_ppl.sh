#!/usr/bin/env bash
# GPU-agnostic Dolly-500 full metric + Llama-3-8B PPL evaluator for Table 5 & Table 8.
# Memory requirement: ~16-18 GB VRAM when PPL is enabled (Llama-3-8B bf16), or CPU-only with --no-ppl.
#
# Usage (choose GPU via CUDA_VISIBLE_DEVICES at runtime):
#   CUDA_VISIBLE_DEVICES=1 bash scripts/eval_table8_dolly_ppl.sh
#   bash scripts/eval_table8_dolly_ppl.sh --no-ppl
#   CUDA_VISIBLE_DEVICES=1 bash scripts/eval_table8_dolly_ppl.sh --kgw-file path/to/file.jsonl --out path/to/report.md
set -euo pipefail
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_DIR}"

if [ -f "/app/wwx/miniconda3/etc/profile.d/conda.sh" ]; then
  # shellcheck disable=SC1091
  source "/app/wwx/miniconda3/etc/profile.d/conda.sh"
  conda activate wm
fi

KGW_FILE="checkpoints/warmup_debias_round3/dual_conf_reg/eval/wd_r3_dual_conf_reg_dolly_test.jsonl"
OUT_MD="baselines/results/dolly/wd_r3_dual_conf_reg_dolly_report_full.md"
EXTRA_ARGS=()

while [ "$#" -gt 0 ]; do
  case "$1" in
    --kgw-file)
      KGW_FILE="$2"; shift 2 ;;
    --out)
      OUT_MD="$2"; shift 2 ;;
    *)
      EXTRA_ARGS+=("$1"); shift ;;
  esac
done

if [ ! -f "${KGW_FILE}" ]; then
  echo "[ERROR] Dolly-500 JSONL not found: ${KGW_FILE}" >&2
  exit 1
fi

CLEAN_FILE="wm_test/base_qwen2_5_0_5b_dolly15k_test_gamma0.5.jsonl"
PPL_MODEL="/shared/public_models/Llama-3-8B"
[ -d "${PPL_MODEL}" ] || PPL_MODEL="/app/public_models/Llama-3-8B"
GEN_TOK="/shared/public_models/Qwen2.5-0.5B"
[ -d "${GEN_TOK}" ] || GEN_TOK="/app/public_models/Qwen2.5-0.5B"
TEACHER_TOK="/shared/public_models/Qwen2.5-14B-Instruct"
[ -d "${TEACHER_TOK}" ] || TEACHER_TOK="/app/public_models/Qwen2.5-14B-Instruct"

mkdir -p "$(dirname "${OUT_MD}")"

echo "=== [Table 5 & 8 Dolly-500 Full Eval] CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-<all>} ==="
echo "  KGW_FILE=${KGW_FILE}"
echo "  PPL_MODEL=${PPL_MODEL}"
echo "  OUT_MD=${OUT_MD}"

python wm_test/evaluate_compare_metrics.py \
  --kgw-file "${KGW_FILE}" \
  --clean-file "${CLEAN_FILE}" \
  --tokenizer "${TEACHER_TOK}" \
  --ppl-model "${PPL_MODEL}" \
  --ppl-generation-tokenizer "${GEN_TOK}" \
  --output "${OUT_MD}" \
  "${EXTRA_ARGS[@]}"

echo "=== DONE! Report saved to ${OUT_MD} ==="
