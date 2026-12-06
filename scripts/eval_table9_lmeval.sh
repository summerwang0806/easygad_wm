#!/usr/bin/env bash
# GPU-agnostic lm-evaluation-harness runner for missing ICML 2027 Table 9 models.
# Evaluates: arc_easy, hellaswag, piqa, boolq, lambada_openai (~2-3 GB VRAM for 0.5B).
#
# Usage (choose GPU via CUDA_VISIBLE_DEVICES at runtime):
#   CUDA_VISIBLE_DEVICES=4 bash scripts/eval_table9_lmeval.sh
#   CUDA_VISIBLE_DEVICES=4 bash scripts/eval_table9_lmeval.sh wd_r3_dual_conf_reg clean_warmup_control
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

if ! command -v lm_eval >/dev/null 2>&1; then
  echo "[ERROR] lm_eval CLI not found in current conda env." >&2
  exit 1
fi

if [ "$#" -gt 0 ]; then
  MODELS=("$@")
else
  MODELS=(
    wd_r3_dual_conf_reg
    base_qwen25_05b
    clean_warmup_control
    clean_gad_control
    up_dipper_delta3_warmup
    tp_delta3_warmup
    kgw_delta3_warmup
    kgw_delta3_gad
    up_dipper_delta3_gad
    tp_delta3_gad
  )
fi

OUT_ROOT="baselines/results/lm_eval_all"
mkdir -p "${OUT_ROOT}"

echo "=== [Table 9 lm_eval] CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-<all>} | ${#MODELS[@]} models ==="

for m in "${MODELS[@]}"; do
  EXISTING="$(find "${OUT_ROOT}/${m}" -name "results_*.json" 2>/dev/null | head -n 1 || true)"
  if [ -n "${EXISTING}" ]; then
    echo "[SKIP] Already finished ${m}: ${EXISTING}"
    continue
  fi

  CKPT="$(python -c "
import importlib.util
from pathlib import Path
spec = importlib.util.spec_from_file_location('m11', 'wm_basin/11_plot_watermark_basins.py')
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
print(mod.resolve_checkpoint_path(mod.DEFAULT_MODELS['${m}']['path']))
")"

  if [ ! -d "${CKPT}" ]; then
    echo "[WARN] Missing checkpoint for ${m}: ${CKPT}"
    continue
  fi

  echo "--- [lm_eval] ${m} (${CKPT}) ---"
  python - \
    --model hf \
    --model_args "pretrained=${CKPT},dtype=bfloat16,trust_remote_code=True" \
    --tasks arc_easy,hellaswag,piqa,boolq,lambada_openai \
    --batch_size auto \
    --output_path "${OUT_ROOT}/${m}" <<'PY'
import sys
from transformers import PreTrainedModel

_orig_fp = PreTrainedModel.from_pretrained.__func__

@classmethod
def _compat_from_pretrained(cls, *args, **kwargs):
    if "dtype" in kwargs and "torch_dtype" not in kwargs:
        kwargs["torch_dtype"] = kwargs.pop("dtype")
    return _orig_fp(cls, *args, **kwargs)

PreTrainedModel.from_pretrained = _compat_from_pretrained

from lm_eval.__main__ import cli_evaluate
sys.exit(cli_evaluate())
PY
done

python - <<'PY'
import json
from pathlib import Path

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

p0 = roots[0]
if p0.is_dir():
    for f in sorted(p0.glob("*_lmeval.json")):
        parse_result(f, f.name.replace("_lmeval.json", ""))

p1 = roots[1]
if p1.is_dir():
    for d in sorted(p1.iterdir()):
        if not d.is_dir():
            continue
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

out_md = Path("baselines/results/lm_eval_all/summary_table9_lmeval.md")
out_json = Path("baselines/results/lm_eval_all/summary_table9_lmeval.json")
out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
out_json.write_text(json.dumps(records, indent=2) + "\n", encoding="utf-8")
print(f"[DONE] Saved {len(records)} models -> {out_md}")
PY
