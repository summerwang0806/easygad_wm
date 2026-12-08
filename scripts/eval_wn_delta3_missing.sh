#!/usr/bin/env bash
# GPU-agnostic evaluator for missing delta=3.0, strength=2.5 WN baselines:
#   - wn_delta3_warmup_s2.5  (WN SFT:  Dolly-500 + lm-eval + SQuAD 1.1)
#   - wn_delta3_gad_s2.5     (WN GAD:  lm-eval + SQuAD 1.1; Dolly-500 already done)
#
# Strictly delta=3.0 (gamma=0.5, strength=2.5). Does NOT touch delta=6.
#
# Usage (choose GPU via CUDA_VISIBLE_DEVICES at runtime):
#   CUDA_VISIBLE_DEVICES=3 bash scripts/eval_wn_delta3_missing.sh wn_delta3_warmup_s2.5
#   CUDA_VISIBLE_DEVICES=6 bash scripts/eval_wn_delta3_missing.sh wn_delta3_gad_s2.5
#   CUDA_VISIBLE_DEVICES=3 bash scripts/eval_wn_delta3_missing.sh          # defaults to wn_delta3_warmup_s2.5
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

if [ -z "${CUDA_VISIBLE_DEVICES:-}" ] && [ -n "${SQUAD_WORKERS:-}" ]; then
  export CUDA_VISIBLE_DEVICES="${SQUAD_WORKERS%%,*}"
fi

if [ -z "${CUDA_VISIBLE_DEVICES:-}" ]; then
  echo "[ERROR] Please set CUDA_VISIBLE_DEVICES (or SQUAD_WORKERS) explicitly (e.g., CUDA_VISIBLE_DEVICES=0 bash $0 wn_delta3_gad_s2.5)" >&2
  exit 1
fi

if [ "$#" -gt 0 ]; then
  MODELS=("$@")
else
  MODELS=(wn_delta3_warmup_s2.5)
fi

BASE_TOK="/shared/public_models/Qwen2.5-0.5B"
[ -d "${BASE_TOK}" ] || BASE_TOK="/app/public_models/Qwen2.5-0.5B"

DOLLY_TEST="data/dolly15k_qwen2_5_14b_kgw_gamma0.5_delta3_newtest.parquet"
LMEVAL_ROOT="baselines/results/lm_eval_all"
mkdir -p "${LMEVAL_ROOT}" baselines/results/dolly baselines/results/squad_all wn

for m in "${MODELS[@]}"; do
  case "${m}" in
    wn_delta3_warmup_s2.5)
      RULES="wn/acl_rules_tp_warmup_Qwen2.5-0.5B_gamma0.5_delta3_fp32.json"
      STRENGTH="2.5"
      RUN_DOLLY="1"
      DOLLY_JSONL="wn/wn_Qwen2.5-0.5B_gamma0.5_delta3_warmup_s2.5.jsonl"
      DOLLY_REPORT="baselines/results/dolly/wn_delta3_warmup_s2.5_dolly_report_full.md"
      ;;
    wn_delta3_gad_s2.5)
      RULES="wn/acl_rules_gad_Qwen2.5-0.5B_gamma0.5_delta3_fp32.json"
      STRENGTH="2.5"
      RUN_DOLLY="0"
      DOLLY_JSONL="wn/wn_Qwen2.5-0.5B_gamma0.5_delta3_gad_new.jsonl"
      DOLLY_REPORT="baselines/results/dolly/wn_delta3_gad_s2.5_dolly_report_full.md"
      ;;
    *)
      echo "[ERROR] Unsupported model '${m}'. Allowed (delta=3 only): wn_delta3_warmup_s2.5, wn_delta3_gad_s2.5" >&2
      exit 1
      ;;
  esac

  CKPT="$(python -c "
import importlib.util
spec = importlib.util.spec_from_file_location('m11', 'wm_basin/11_plot_watermark_basins.py')
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
print(mod.resolve_checkpoint_path(mod.DEFAULT_MODELS['${m}']['path']))
")"

  if [ ! -d "${CKPT}" ]; then
    echo "[ERROR] Missing checkpoint for ${m}: ${CKPT}" >&2
    exit 1
  fi
  if [ ! -f "${RULES}" ]; then
    echo "[ERROR] Missing WN rules for ${m}: ${RULES}" >&2
    exit 1
  fi

  echo "========================================================================"
  echo "=== [WN delta=3.0 Eval] ${m} | CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES} ==="
  echo "  CKPT     : ${CKPT}"
  echo "  RULES    : ${RULES} (strength=${STRENGTH})"
  echo "  RUN_DOLLY: ${RUN_DOLLY}"
  echo "========================================================================"

  # --------------------------------------------------------------------------
  # Stage 1: Dolly-500 WN Generation + Pure KGW + ROUGE/Rep + Llama-3-8B PPL
  # --------------------------------------------------------------------------
  if [ "${RUN_DOLLY}" = "1" ]; then
    if [ ! -f "${DOLLY_JSONL}" ]; then
      echo "--- [Stage 1a] Dolly-500 WN generation -> ${DOLLY_JSONL} ---"
      VLLM_USE_V1=0 python wm_test/generate_wn_score.py \
        --input "${DOLLY_TEST}" \
        --student-model "${CKPT}" \
        --tokenizer "${BASE_TOK}" \
        --rules "${RULES}" \
        --output "${DOLLY_JSONL}" \
        --strength "${STRENGTH}" \
        --gamma 0.5 \
        --kgw-delta 3.0 \
        --hash-key 15485863 \
        --max-prompt-tokens 6144 \
        --max-new-tokens 1536 \
        --temperature 0.7 \
        --top-p 0.9 \
        --seed 42 \
        --batch-size 16 \
        --gpu-memory-utilization 0.65
    else
      echo "[SKIP Stage 1a] Dolly-500 WN JSONL already exists: ${DOLLY_JSONL}"
    fi

    echo "--- [Stage 1b] Dolly-500 Pure KGW + Quality + Llama-3-8B PPL -> ${DOLLY_REPORT} ---"
    bash scripts/eval_table8_dolly_ppl.sh \
      --kgw-file "${DOLLY_JSONL}" \
      --out "${DOLLY_REPORT}"
  fi

  # --------------------------------------------------------------------------
  # Stage 2: lm-evaluation-harness with exact WN forward logits hook
  # --------------------------------------------------------------------------
  EXISTING_LM="$(find "${LMEVAL_ROOT}/${m}" -name "results_*.json" 2>/dev/null | head -n 1 || true)"
  if [ -n "${EXISTING_LM}" ]; then
    echo "[SKIP Stage 2] lm_eval already exists for ${m}: ${EXISTING_LM}"
  else
    echo "--- [Stage 2] lm_eval (with WN logits hook) -> ${LMEVAL_ROOT}/${m} ---"
    WN_RULES_ENV="${RULES}" WN_STRENGTH_ENV="${STRENGTH}" WN_TOK_ENV="${BASE_TOK}" \
    python - \
      --model hf \
      --model_args "pretrained=${CKPT},tokenizer=${BASE_TOK},dtype=bfloat16,trust_remote_code=True" \
      --tasks arc_easy,hellaswag,piqa,boolq,lambada_openai \
      --batch_size auto \
      --output_path "${LMEVAL_ROOT}/${m}" <<'PY'
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path.cwd()))
import torch
from transformers import AutoTokenizer, PreTrainedModel
from baseline_acl.inverse_watermark import RuleTable, TransformersInverseWatermarkProcessor

RULES_PATH = Path(os.environ["WN_RULES_ENV"])
STRENGTH = float(os.environ["WN_STRENGTH_ENV"])
TOK_PATH = Path(os.environ["WN_TOK_ENV"])

rules = RuleTable.load(RULES_PATH)
tok = AutoTokenizer.from_pretrained(str(TOK_PATH), local_files_only=True, trust_remote_code=True)
rules.validate_tokenizer(tok)
print(f"[WN-Hook] Loaded rules={RULES_PATH} (vocab={rules.vocab_size}, max_prefix={rules.max_prefix}, "
      f"prefixes={len(rules.prefix_scores)}, strength={STRENGTH})", flush=True)


def make_wn_forward_hook(rule_table: RuleTable, strength: float):
    vocab_size = rule_table.vocab_size
    max_prefix = rule_table.max_prefix
    prefix_scores = rule_table.prefix_scores

    # Pre-pack global bias vector on CPU; move lazily per (device, dtype)
    global_cpu = torch.zeros(vocab_size, dtype=torch.float32)
    for tid, sc in rule_table.global_scores.items():
        if sc:
            global_cpu[tid] = strength * sc

    # Pre-pack each prefix into parallel lists of (token_ids, -strength * weight * score)
    prefix_packed = {}
    for pref, (weight, scores) in prefix_scores.items():
        if not weight:
            continue
        tids = []
        deltas = []
        for tid, sc in scores.items():
            if sc:
                tids.append(tid)
                deltas.append(-strength * weight * sc)
        if tids:
            prefix_packed[pref] = (tids, deltas)

    device_cache = {}

    def _get_global(device, dtype):
        key = (device, dtype)
        vec = device_cache.get(key)
        if vec is None:
            vec = global_cpu.to(device=device, dtype=dtype)
            device_cache[key] = vec
        return vec

    def _apply_wn(input_ids: torch.Tensor, logits: torch.Tensor) -> torch.Tensor:
        if strength == 0.0:
            return logits
        if logits.ndim != 3 or logits.shape[-1] < vocab_size:
            raise ValueError(f"Unexpected logits shape {tuple(logits.shape)} for vocab_size={vocab_size}")
        g = _get_global(logits.device, logits.dtype)
        logits[..., :vocab_size] -= g

        if not max_prefix or not prefix_packed:
            return logits

        bsz, seq_len, _ = logits.shape
        ids_cpu = input_ids.detach().cpu().tolist()
        b_idx = []
        t_idx = []
        v_idx = []
        d_val = []

        if seq_len == input_ids.shape[1]:
            for b, seq in enumerate(ids_cpu):
                n = len(seq)
                for t in range(n):
                    max_l = min(max_prefix, t + 1)
                    for length in range(1, max_l + 1):
                        packed = prefix_packed.get(tuple(seq[t + 1 - length : t + 1]))
                        if packed is not None:
                            tids, deltas = packed
                            k = len(tids)
                            b_idx.extend([b] * k)
                            t_idx.extend([t] * k)
                            v_idx.extend(tids)
                            d_val.extend(deltas)
        elif seq_len == 1:
            for b, seq in enumerate(ids_cpu):
                n = len(seq)
                max_l = min(max_prefix, n)
                for length in range(1, max_l + 1):
                    packed = prefix_packed.get(tuple(seq[n - length : n]))
                    if packed is not None:
                        tids, deltas = packed
                        k = len(tids)
                        b_idx.extend([b] * k)
                        t_idx.extend([0] * k)
                        v_idx.extend(tids)
                        d_val.extend(deltas)
        else:
            raise ValueError(
                f"Cannot align input_ids shape {tuple(input_ids.shape)} with logits shape {tuple(logits.shape)}"
            )

        if b_idx:
            bt = torch.tensor(b_idx, dtype=torch.long, device=logits.device)
            tt = torch.tensor(t_idx, dtype=torch.long, device=logits.device)
            vt = torch.tensor(v_idx, dtype=torch.long, device=logits.device)
            dt = torch.tensor(d_val, dtype=logits.dtype, device=logits.device)
            logits.index_put_((bt, tt, vt), dt, accumulate=True)
        return logits

    def _hook(module, args, kwargs, output):
        input_ids = kwargs.get("input_ids") if kwargs else None
        if input_ids is None and args:
            input_ids = args[0]
        if input_ids is None:
            return output
        if hasattr(output, "logits") and output.logits is not None:
            _apply_wn(input_ids, output.logits)
            return output
        if isinstance(output, tuple) and len(output) > 0 and torch.is_tensor(output[0]):
            _apply_wn(input_ids, output[0])
            return output
        return output

    return _hook, _apply_wn


# 1-second mathematical equivalence sanity check against TransformersInverseWatermarkProcessor
_hook_fn, _apply_fn = make_wn_forward_hook(rules, STRENGTH)
_sample_prefs = [p for p in rules.prefix_scores.keys() if len(p) == min(2, rules.max_prefix)][:2]
if not _sample_prefs:
    _sample_prefs = list(rules.prefix_scores.keys())[:2]
_seq = [10, 20] + (list(_sample_prefs[0]) if _sample_prefs else []) + [30] + (list(_sample_prefs[-1]) if _sample_prefs else []) + [40]
_ids = torch.tensor([_seq], dtype=torch.long)
_raw = torch.randn(1, len(_seq), rules.vocab_size, dtype=torch.float32)
_vec_out = _apply_fn(_ids, _raw.clone())
_ref_proc = TransformersInverseWatermarkProcessor(rules, STRENGTH)
_max_err = 0.0
for _t in range(len(_seq)):
    _ref_row = _ref_proc(_ids[:, : _t + 1], _raw[:, _t, :].clone())
    _max_err = max(_max_err, float((_vec_out[:, _t, :] - _ref_row).abs().max().item()))
_delta_norm = float((_vec_out - _raw).abs().max().item())
assert _delta_norm > 0.01, f"WN hook produced no logit change (delta={_delta_norm})"
assert _max_err < 1e-4, f"WN hook mismatch vs TransformersInverseWatermarkProcessor: max_err={_max_err}"
print(f"[WN-Hook Self-Check] PASSED (max_abs_diff={_max_err:.2e}, max_logit_shift={_delta_norm:.4f})", flush=True)

_orig_fp = PreTrainedModel.from_pretrained.__func__

@classmethod
def _wn_compat_from_pretrained(cls, *args, **kwargs):
    if "dtype" in kwargs and "torch_dtype" not in kwargs:
        kwargs["torch_dtype"] = kwargs.pop("dtype")
    model = _orig_fp(cls, *args, **kwargs)
    if not getattr(model, "_wn_hook_attached", False):
        model.register_forward_hook(_hook_fn, with_kwargs=True)
        model._wn_hook_attached = True
        print(f"[WN-Hook] Attached WN forward hook to {type(model).__name__}", flush=True)
    return model

PreTrainedModel.from_pretrained = _wn_compat_from_pretrained

from lm_eval.__main__ import cli_evaluate
sys.exit(cli_evaluate())
PY
  fi

  # --------------------------------------------------------------------------
  # Stage 3: SQuAD 1.1 (0-shot, 10,570 questions) with WN LogitsProcessor
  # Optional multi-GPU / multi-process acceleration via SQUAD_WORKERS="0,0,0,0,1,1,2,2"
  # --------------------------------------------------------------------------
  if [ -n "${SQUAD_WORKERS:-}" ]; then
    IFS=',' read -r -a WORKER_GPUS <<< "${SQUAD_WORKERS}"
    NUM_SHARDS="${#WORKER_GPUS[@]}"
    echo "--- [Stage 3] SQuAD 1.1 (WN strength=${STRENGTH}, ${NUM_SHARDS}-way parallel on GPUs: ${SQUAD_WORKERS}) -> ${m} ---"
    SHARD_PIDS=()
    for ((i=0; i<NUM_SHARDS; i++)); do
      WGPU="${WORKER_GPUS[$i]}"
      echo "  [Launch] shard ${i}/${NUM_SHARDS} on GPU ${WGPU}"
      CUDA_VISIBLE_DEVICES="${WGPU}" python down/SQuAD/run_squad.py \
        --model-path "${CKPT}" \
        --tokenizer-path "${BASE_TOK}" \
        --result-name "${m}" \
        --wn-rules "${RULES}" \
        --wn-strength "${STRENGTH}" \
        --num-shards "${NUM_SHARDS}" \
        --shard-idx "${i}" &
      SHARD_PIDS+=("$!")
      sleep 2
    done
    FAILED=0
    for ((i=0; i<NUM_SHARDS; i++)); do
      if ! wait "${SHARD_PIDS[$i]}"; then
        echo "[ERROR] SQuAD shard ${i}/${NUM_SHARDS} failed!" >&2
        FAILED=1
      fi
    done
    if [ "${FAILED}" -ne 0 ]; then
      exit 1
    fi
    echo "--- [Stage 3 merge] Merging ${NUM_SHARDS} shards and scoring official SQuAD 1.1 -> ${m} ---"
    CUDA_VISIBLE_DEVICES="${WORKER_GPUS[0]}" python down/SQuAD/run_squad.py \
      --model-path "${CKPT}" \
      --tokenizer-path "${BASE_TOK}" \
      --result-name "${m}" \
      --wn-rules "${RULES}" \
      --wn-strength "${STRENGTH}"
  else
    echo "--- [Stage 3] SQuAD 1.1 (WN strength=${STRENGTH}) -> ${m} ---"
    python down/SQuAD/run_squad.py \
      --model-path "${CKPT}" \
      --tokenizer-path "${BASE_TOK}" \
      --result-name "${m}" \
      --wn-rules "${RULES}" \
      --wn-strength "${STRENGTH}"
  fi

done

# Refresh combined Table 9 summaries (lm_eval + SQuAD)
python - <<'PY'
import json
from pathlib import Path

# 1) lm_eval summary
roots = [Path("baselines/results/lm_eval"), Path("baselines/results/lm_eval_all")]
records = {}

def parse_result(path: Path, name: str):
    doc = json.loads(path.read_text(encoding="utf-8"))
    res = doc.get("results", {})
    arc = res.get("arc_easy", {}).get("acc_norm,none", res.get("arc_easy", {}).get("acc,none"))
    hs = res.get("hellaswag", {}).get("acc_norm,none", res.get("hellaswag", {}).get("acc,none"))
    piqa = res.get("piqa", {}).get("acc_norm,none", res.get("piqa", {}).get("acc,none"))
    boolq = res.get("boolq", {}).get("acc,none")
    lam_acc = res.get("lambada_openai", {}).get("acc,none")
    lam_ppl = res.get("lambada_openai", {}).get("perplexity,none")
    vals = [v for v in (arc, hs, piqa, boolq) if v is not None]
    avg4 = sum(vals) / len(vals) if len(vals) == 4 else None
    records[name] = {
        "arc_easy": arc * 100 if arc is not None else None,
        "hellaswag": hs * 100 if hs is not None else None,
        "piqa": piqa * 100 if piqa is not None else None,
        "boolq": boolq * 100 if boolq is not None else None,
        "avg4": avg4 * 100 if avg4 is not None else None,
        "lambada_acc": lam_acc * 100 if lam_acc is not None else None,
        "lambada_ppl": lam_ppl,
        "source": str(path),
    }

if roots[0].is_dir():
    for f in sorted(roots[0].glob("*_lmeval.json")):
        parse_result(f, f.name.replace("_lmeval.json", ""))
if roots[1].is_dir():
    for d in sorted(roots[1].iterdir()):
        if d.is_dir():
            jsons = sorted(d.rglob("results_*.json"))
            if jsons:
                parse_result(jsons[-1], d.name)

def fmt(v):
    return f"{v:.2f}" if v is not None else "--"

lines = [
    "# Table 9 lm-evaluation-harness Summary",
    "",
    "| Model | ARC-Easy | HellaSwag | PIQA | BoolQ | Avg (4) | LAMBADA Acc | LAMBADA PPL |",
    "|---|---:|---:|---:|---:|---:|---:|---:|",
]
for name in sorted(records):
    r = records[name]
    lines.append(
        f"| `{name}` | {fmt(r['arc_easy'])} | {fmt(r['hellaswag'])} | {fmt(r['piqa'])} | "
        f"{fmt(r['boolq'])} | {fmt(r['avg4'])} | {fmt(r['lambada_acc'])} | {fmt(r['lambada_ppl'])} |"
    )

Path("baselines/results/lm_eval_all/summary_table9_lmeval.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
Path("baselines/results/lm_eval_all/summary_table9_lmeval.json").write_text(json.dumps(records, indent=2) + "\n", encoding="utf-8")
print(f"[DONE] Refreshed lm_eval summary ({len(records)} models)")

# 2) SQuAD summary
res_dir = Path("down/SQuAD/results")
rows = []
if res_dir.is_dir():
    for sf in sorted(set(res_dir.glob("*/summary.json")) | set(res_dir.glob("*/runs/*/summary.json"))):
        d = json.loads(sf.read_text(encoding="utf-8"))
        if d.get("limited_run"):
            continue
        rows.append({
            "result_name": d.get("result_name", sf.parent.name),
            "em": d.get("exact_match"),
            "f1": d.get("f1"),
            "wn_strength": d.get("wn_strength", 0.0),
            "created_at": d.get("created_at", ""),
        })

slines = [
    "# Table 9 SQuAD 1.1 Summary (0-shot dev, 10,570 questions)",
    "",
    "| Result Name | EM | F1 | WN Strength | Created At |",
    "|---|---:|---:|---:|---|",
]
for r in rows:
    em = f"{r['em']:.2f}" if r["em"] is not None else "--"
    f1 = f"{r['f1']:.2f}" if r["f1"] is not None else "--"
    slines.append(f"| `{r['result_name']}` | {em} | {f1} | {r['wn_strength']} | {r['created_at']} |")

Path("baselines/results/squad_all/summary_table9_squad.md").write_text("\n".join(slines) + "\n", encoding="utf-8")
Path("baselines/results/squad_all/summary_table9_squad.json").write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
print(f"[DONE] Refreshed SQuAD summary ({len(rows)} entries)")
PY
