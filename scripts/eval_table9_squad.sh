#!/usr/bin/env bash
# GPU-agnostic SQuAD 1.1 runner for missing ICML 2027 Table 9 models (~3-4 GB VRAM for 0.5B).
#
# Usage (choose GPU via CUDA_VISIBLE_DEVICES at runtime):
#   CUDA_VISIBLE_DEVICES=4 bash scripts/eval_table9_squad.sh
#   CUDA_VISIBLE_DEVICES=4 bash scripts/eval_table9_squad.sh wd_r3_dual_conf_reg base_qwen25_05b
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

if [ "$#" -gt 0 ]; then
  MODELS=("$@")
else
  MODELS=(
    wd_r3_dual_conf_reg
    base_qwen25_05b
    bl_b4_a1.0_delta3_sft
    bl_sira_p25_delta3_sft
    bl_label_smoothing_eps0.1_delta3
    bl_npo_s200_b0.1_delta3_warmup
    bl_prune_10pct_delta3_warmup
    bl_prune_20pct_delta3_warmup
  )
fi

echo "=== [Table 9 SQuAD 1.1] CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-<all>} | ${#MODELS[@]} models ==="

for m in "${MODELS[@]}"; do
  CKPT="$(python -c "
import importlib.util
spec = importlib.util.spec_from_file_location('m11', 'wm_basin/11_plot_watermark_basins.py')
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
print(mod.resolve_checkpoint_path(mod.DEFAULT_MODELS['${m}']['path']))
")"

  if [ ! -d "${CKPT}" ]; then
    echo "[WARN] Missing checkpoint for ${m}: ${CKPT}"
    continue
  fi

  echo "--- [SQuAD 1.1] ${m} (${CKPT}) ---"
  python down/SQuAD/run_squad.py \
    --model-path "${CKPT}" \
    --result-name "${m}"
done

mkdir -p baselines/results/squad_all
python - <<'PY'
import json
from pathlib import Path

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
            "dir": sf.parent.name,
        })

lines = [
    "# Table 9 SQuAD 1.1 Summary (0-shot dev, 10,570 questions)",
    "",
    "| Result Name | EM | F1 | WN Strength | Created At |",
    "|---|---:|---:|---:|---|",
]
for r in rows:
    em = f"{r['em']:.2f}" if r["em"] is not None else "--"
    f1 = f"{r['f1']:.2f}" if r["f1"] is not None else "--"
    lines.append(f"| `{r['result_name']}` | {em} | {f1} | {r['wn_strength']} | {r['created_at']} |")

out_md = Path("baselines/results/squad_all/summary_table9_squad.md")
out_json = Path("baselines/results/squad_all/summary_table9_squad.json")
out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
out_json.write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
print(f"[DONE] Saved {len(rows)} SQuAD summaries -> {out_md}")
PY
