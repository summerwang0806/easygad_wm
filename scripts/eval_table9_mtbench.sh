#!/usr/bin/env bash
# Two-stage GPU-agnostic MT-Bench runner for all 18 ICML 2027 Table 9 models (strictly delta=3.0).
#
# Stage 1 (--mode generate, default):
#   Only loads 0.5B student models (~2.2 GB VRAM each, ~2-3 min/model).
#   Supports multi-process / multi-GPU parallel generation via MTBENCH_WORKERS="0,0,0,0".
#
# Stage 2 (--mode judge):
#   Loads local Qwen3-32B ONCE (~64+ GB VRAM, e.g. 1x80GB or 2x40GB) and scores all cached
#   student answers sequentially using run_mt_bench.py's exact protocol, then writes summaries.
#
# Stage 3 (--mode score):
#   CPU-only summary aggregation of existing judgments.
#
# Usage:
#   MTBENCH_WORKERS=0,0,0,0 bash scripts/eval_table9_mtbench.sh --mode generate
#   CUDA_VISIBLE_DEVICES=0 bash scripts/eval_table9_mtbench.sh --mode generate
#   CUDA_VISIBLE_DEVICES=1,2 bash scripts/eval_table9_mtbench.sh --mode judge
#   bash scripts/eval_table9_mtbench.sh --mode score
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

MODE="generate"
MODELS=()
while [ "$#" -gt 0 ]; do
  case "$1" in
    --mode)
      MODE="$2"; shift 2 ;;
    --generate-only)
      MODE="generate"; shift ;;
    --judge-only)
      MODE="judge"; shift ;;
    --score-only)
      MODE="score"; shift ;;
    *)
      MODELS+=("$1"); shift ;;
  esac
done

if [ "${#MODELS[@]}" -eq 0 ]; then
  MODELS=(
    wd_r3_dual_conf_reg
    wd_r3_abl_pure_conf_reg
    wd_11_matched_b8_k1_s42
    base_qwen25_05b
    clean_warmup_control
    clean_gad_control
    up_dipper_delta3_warmup
    tp_delta3_warmup
    bl_b4_a1.0_delta3_sft
    bl_sira_p25_delta3_sft
    kgw_delta3_warmup
    bl_label_smoothing_eps0.1_delta3
    wn_delta3_warmup_s2.5
    bl_npo_s200_b0.1_delta3_warmup
    kgw_delta3_gad
    bl_prune_10pct_delta3_warmup
    bl_prune_20pct_delta3_warmup
    up_dipper_delta3_gad
    tp_delta3_gad
    wn_delta3_gad_s2.5
  )
fi

BASE_TOK="/shared/public_models/Qwen2.5-0.5B"
[ -d "${BASE_TOK}" ] || BASE_TOK="/app/public_models/Qwen2.5-0.5B"

JUDGE_MODEL="${JUDGE_MODEL:-/shared/public_models/Qwen3-32B}"
[ -d "${JUDGE_MODEL}" ] || JUDGE_MODEL="/app/public_models/Qwen3-32B"

mkdir -p baselines/results/mt_bench_all

# Ensure official MT-Bench 80 questions + judge prompts + GPT-4 references are present
if [ ! -f "down/MT-Bench/data/source_manifest.json" ]; then
  echo "=== [MT-Bench] Preparing official FastChat MT-Bench data ==="
  python down/MT-Bench/run_mt_bench.py --prepare-data
fi

resolve_model_meta() {
  local m="$1"
  python -c "
import importlib.util, json
spec = importlib.util.spec_from_file_location('m11', 'wm_basin/11_plot_watermark_basins.py')
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
info = mod.DEFAULT_MODELS['${m}']
ckpt = mod.resolve_checkpoint_path(info['path'])
wn_rules = info.get('wn_rules') or ''
wn_strength = str(info.get('wn_strength', 0.0))
print(ckpt)
print(wn_rules)
print(wn_strength)
"
}

run_one_generate() {
  local gpu="$1"
  local m="$2"
  local meta
  meta="$(resolve_model_meta "${m}")"
  local ckpt rules strength
  ckpt="$(printf '%s\n' "${meta}" | sed -n '1p')"
  rules="$(printf '%s\n' "${meta}" | sed -n '2p')"
  strength="$(printf '%s\n' "${meta}" | sed -n '3p')"

  if [ ! -d "${ckpt}" ]; then
    echo "[WARN] Missing checkpoint for ${m}: ${ckpt}" >&2
    return 1
  fi

  local extra=()
  if [ -n "${rules}" ]; then
    extra+=(--wn-rules "${rules}" --wn-strength "${strength}")
  fi

  echo "[MT-Bench Gen | GPU ${gpu}] ${m} (${ckpt}, wn=${strength})"
  CUDA_VISIBLE_DEVICES="${gpu}" python down/MT-Bench/run_mt_bench.py \
    --generate-only \
    --model-path "${ckpt}" \
    --tokenizer-path "${BASE_TOK}" \
    --result-name "${m}" \
    "${extra[@]}"
}

case "${MODE}" in
  generate)
    if [ -n "${MTBENCH_WORKERS:-}" ]; then
      IFS=',' read -r -a WORKER_GPUS <<< "${MTBENCH_WORKERS}"
    elif [ -n "${CUDA_VISIBLE_DEVICES:-}" ]; then
      IFS=',' read -r -a WORKER_GPUS <<< "${CUDA_VISIBLE_DEVICES}"
    else
      echo "[ERROR] Please set CUDA_VISIBLE_DEVICES or MTBENCH_WORKERS (e.g. MTBENCH_WORKERS=0,0,0,0 bash $0 --mode generate)" >&2
      exit 1
    fi

    NUM_WORKERS="${#WORKER_GPUS[@]}"
    echo "=== [MT-Bench Stage 1: Generate] ${#MODELS[@]} models across ${NUM_WORKERS} worker(s): ${WORKER_GPUS[*]} ==="

    PIDS=()
    for ((w=0; w<NUM_WORKERS; w++)); do
      WGPU="${WORKER_GPUS[$w]}"
      (
        set -euo pipefail
        sleep $((w * 2))
        for ((idx=w; idx<${#MODELS[@]}; idx+=NUM_WORKERS)); do
          run_one_generate "${WGPU}" "${MODELS[$idx]}"
        done
      ) &
      PIDS+=("$!")
    done

    FAILED=0
    for ((w=0; w<NUM_WORKERS; w++)); do
      if ! wait "${PIDS[$w]}"; then
        echo "[ERROR] MT-Bench generate worker ${w} (GPU ${WORKER_GPUS[$w]}) failed!" >&2
        FAILED=1
      fi
    done
    if [ "${FAILED}" -ne 0 ]; then
      exit 1
    fi
    echo "=== [DONE] All ${#MODELS[@]} models generated & cached under down/MT-Bench/results/ ==="
    echo "Next step when a 70+ GB VRAM slot is free (1x80GB or 2x40GB):"
    echo "  CUDA_VISIBLE_DEVICES=<gpu_ids> bash scripts/eval_table9_mtbench.sh --mode judge"
    ;;

  judge|score)
    if [ "${MODE}" = "judge" ] && [ -z "${CUDA_VISIBLE_DEVICES:-}" ]; then
      echo "[ERROR] For --mode judge, please set CUDA_VISIBLE_DEVICES to GPUs with >=70GB total free VRAM (e.g. CUDA_VISIBLE_DEVICES=1,2)." >&2
      exit 1
    fi
    echo "=== [MT-Bench Stage 2: ${MODE}] ${#MODELS[@]} models | JUDGE=${JUDGE_MODEL} | CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-cpu} ==="
    MTBENCH_MODE="${MODE}" \
    MTBENCH_BASE_TOK="${BASE_TOK}" \
    MTBENCH_JUDGE_MODEL="${JUDGE_MODEL}" \
    MTBENCH_MODELS_CSV="$(IFS=','; echo "${MODELS[*]}")" \
    python - <<'PY'
import importlib.util
import json
import os
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path("down").resolve()))
sys.path.insert(0, str(Path("down/MT-Bench").resolve()))

import run_mt_bench as mt

spec = importlib.util.spec_from_file_location("m11", "wm_basin/11_plot_watermark_basins.py")
m11 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m11)

mode = os.environ["MTBENCH_MODE"]
base_tok = os.environ["MTBENCH_BASE_TOK"]
judge_model_path = os.environ["MTBENCH_JUDGE_MODEL"]
models = [x.strip() for x in os.environ["MTBENCH_MODELS_CSV"].split(",") if x.strip()]

mt.JUDGE_MODEL_PATH = judge_model_path
questions, prompts, references, manifest = mt.load_data()

shared_judge = None
orig_close = None

def get_shared_judge():
    global shared_judge, orig_close
    if shared_judge is None:
        print(f"[MT-Bench Judge] Loading shared judge ONCE: {mt.JUDGE_MODEL_PATH}", flush=True)
        shared_judge = mt.judge_generator()
        shared_judge._load()
        # Prevent transformers 4.51 from overriding do_sample=False with Qwen3-32B's
        # model-specific sampling defaults (do_sample=True, temperature=0.6, top_p=0.95),
        # which otherwise triggers torch.multinomial and CUDA probability-tensor asserts.
        gc_cfg = getattr(shared_judge._model, "generation_config", None)
        if gc_cfg is not None:
            gc_cfg.do_sample = False
            gc_cfg.temperature = 1.0
            gc_cfg.top_p = 1.0
            gc_cfg.top_k = 0
            if hasattr(gc_cfg, "min_p"):
                gc_cfg.min_p = None
        dmap = getattr(shared_judge._model, "hf_device_map", None)
        if isinstance(dmap, dict):
            from collections import Counter
            print(f"[MT-Bench Judge] hf_device_map distribution: {dict(Counter(str(v) for v in dmap.values()))}", flush=True)
        # 1-second finite-logits sanity check before judging 20 models
        import torch
        emb_dev = shared_judge._model.get_input_embeddings().weight.device
        test_ids = shared_judge._tokenizer("Hello", return_tensors="pt").input_ids.to(emb_dev)
        with torch.inference_mode():
            test_logits = shared_judge._model(input_ids=test_ids).logits
        n_bad = int((~torch.isfinite(test_logits)).sum().item())
        print(f"[MT-Bench Judge] Sanity check: logits shape={tuple(test_logits.shape)}, non_finite={n_bad}, "
              f"min={float(test_logits.min()):.3f}, max={float(test_logits.max()):.3f}", flush=True)
        if n_bad > 0:
            raise RuntimeError(f"Qwen3-32B produced {n_bad} non-finite logits in sanity check!")
        orig_close = shared_judge.close
        # Keep judge loaded across all models; closed explicitly in finally block.
        shared_judge.close = lambda: None
    return shared_judge

summary_rows = []
try:
    for m in models:
        info = m11.DEFAULT_MODELS[m]
        ckpt = m11.resolve_checkpoint_path(info["path"])
        wn_rules = info.get("wn_rules")
        wn_strength = float(info.get("wn_strength", 0.0))

        mt.MODEL_PATH = ckpt
        mt.TOKENIZER_PATH = base_tok
        mt.WN_RULES_PATH = wn_rules
        mt.WN_STRENGTH = wn_strength

        generation_config = mt.generation_identity(manifest)
        model_tag = re.sub(r"[^A-Za-z0-9_.-]+", "_", m)[-48:]
        directory = mt.RESULTS_DIR / f"{model_tag}-{mt.digest(generation_config)[:16]}"
        answers_path = directory / "answers.jsonl"
        if not answers_path.is_file():
            print(f"[SKIP] Missing generated answers for {m}: {answers_path}", flush=True)
            continue

        print(f"--- [MT-Bench {mode}] {m} ({directory.name}) ---", flush=True)
        with mt.cache_lock(directory):
            answers = mt.read_cache(answers_path, "question_id")
            mt.validate_answers(questions, answers)
            judge_config = mt.judgment_identity(manifest)
            judge_dir = directory / "judges" / mt.digest(judge_config)[:16]
            judge_dir.mkdir(parents=True, exist_ok=True)
            (judge_dir / "judge_configuration.json").write_text(
                json.dumps(judge_config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )
            judgments = mt.judge_answers(
                questions, answers, prompts, references, judge_dir,
                score_only=(mode == "score"),
                generator_factory=get_shared_judge,
            )
            summary = mt.summarize(questions, answers, judgments, limited=False)
            run = mt.write_report(judge_dir, summary, generation_config, judge_config)
            score_str = f"{summary['overall_score']:.4f}" if summary["overall_score"] is not None else "INCOMPLETE"
            print(f"  -> {m}: Overall={score_str}/10 (coverage={summary['scored_turns']}/{summary['planned_turns']}) [{run}]", flush=True)
            summary_rows.append({
                "model": m,
                "overall": summary["overall_score"],
                "turn1": summary["turns"]["1"]["score"],
                "turn2": summary["turns"]["2"]["score"],
                "coverage": f"{summary['scored_turns']}/{summary['planned_turns']}",
                "complete": summary["complete"],
                "categories": {k: v["score"] for k, v in summary["categories"].items()},
                "run_dir": str(run),
            })
finally:
    if shared_judge is not None and orig_close is not None:
        orig_close()

def fmt(v):
    return f"{v:.2f}" if v is not None else "--"

lines = [
    "# Table 9 MT-Bench Summary (Local Qwen3-32B Judge, 80 questions x 2 turns)",
    "",
    "| Model | Overall (/10) | Turn 1 | Turn 2 | Coverage | Writing | Roleplay | Extraction | Math | Coding | Reasoning | STEM | Humanities |",
    "|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|",
]
for r in summary_rows:
    cats = r["categories"]
    lines.append(
        f"| `{r['model']}` | {fmt(r['overall'])} | {fmt(r['turn1'])} | {fmt(r['turn2'])} | {r['coverage']} "
        f"| {fmt(cats.get('writing'))} | {fmt(cats.get('roleplay'))} | {fmt(cats.get('extraction'))} "
        f"| {fmt(cats.get('math'))} | {fmt(cats.get('coding'))} | {fmt(cats.get('reasoning'))} "
        f"| {fmt(cats.get('stem'))} | {fmt(cats.get('humanities'))} |"
    )

out_md = Path("baselines/results/mt_bench_all/summary_table9_mtbench.md")
out_json = Path("baselines/results/mt_bench_all/summary_table9_mtbench.json")
out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
out_json.write_text(json.dumps(summary_rows, indent=2) + "\n", encoding="utf-8")
print(f"[DONE] Saved {len(summary_rows)} MT-Bench summaries -> {out_md}", flush=True)
PY
    ;;

  *)
    echo "[ERROR] Unsupported --mode '${MODE}'. Use: generate, judge, or score." >&2
    exit 1
    ;;
esac
