#!/usr/bin/env python3
"""Aggregate all overnight warmup_debias results (WM-Basin 100x450 + Dolly quality/KGW)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]

EXPERIMENTS = [
    ("wd_d3_01_vanilla", "01_vanilla_sft_ctrl", "01_vanilla_sft_ctrl/eval"),
    ("wd_d3_02_poe_uncond", "02_prompt_blind_poe", "02_prompt_blind_poe/step2_poe_student/eval"),
    ("wd_d3_03_lexical_sink", "03_local_lexical_sink", "03_local_lexical_sink/eval"),
    ("wd_d3_04_cross_loss_sam", "04_cross_loss_sam", "04_cross_loss_sam/eval"),
    ("wd_d3_05_curv_adamw", "05_curvature_damped_adamw", "05_curvature_damped_adamw/eval"),
    ("wd_d3_06_head_sam", "06_output_head_sam", "06_output_head_sam/eval"),
    ("wd_d3_07_entropy_kl", "07_entropy_kl_anchor", "07_entropy_kl_anchor/eval"),
]


def load_json_if_exists(path: Path) -> Any:
    if path.exists():
        with path.open("r", encoding="utf-8") as f:
            return json.load(f)
    return None


def fmt_pct(val: Any) -> str:
    if val is None:
        return "—"
    return f"{float(val) * 100:.1f}%" if float(val) <= 1.0 else f"{float(val):.1f}%"


def fmt_float(val: Any, nd: int = 3) -> str:
    if val is None:
        return "—"
    return f"{float(val):.{nd}f}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-dir", type=str, default=str(REPO_ROOT / "checkpoints/warmup_debias_delta3"))
    parser.add_argument("--output-md", type=str, default=str(REPO_ROOT / "warmup_debias/OVERNIGHT_RESULTS.md"))
    args = parser.parse_args()

    runs_dir = Path(args.runs_dir)
    mw_summary = (
        load_json_if_exists(REPO_ROOT / "wm_basin/results/mw100_summary.json")
        or load_json_if_exists(REPO_ROOT / "wm_basin_work/results/mw100_summary.json")
        or {}
    )
    suspects = mw_summary.get("suspects", mw_summary) if isinstance(mw_summary, dict) else {}

    lines = [
        "# Warmup Debiasing Overnight Results (KGW $\\gamma=0.5, \\delta=3.0$)",
        "",
        "> 理想目标：**`TPR@5%FPR` $\\to 0\\%$**，**`AUROC` 贴近 `0.50`（无反向过冲）**，且 **`ROUGE-L` 不降、`Seq-Rep-3` 不升**。",
        "",
        "| 实验 (`exp_name`) | 方法目录 | `TPR@5%FPR` | `TPR@1%FPR` | `AUROC` | `Pooled Rank` | `Pooled z` | Dolly `ROUGE-L` | `Seq-Rep-3` | Dolly KGW `z` |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for exp_name, label, eval_rel in EXPERIMENTS:
        wb = suspects.get(exp_name, {}) if isinstance(suspects, dict) else {}
        tpr5 = fmt_pct(wb.get("tpr_at_5_fpr", wb.get("tpr_at_0.05")))
        tpr1 = fmt_pct(wb.get("tpr_at_1_fpr", wb.get("tpr_at_0.01")))
        auroc = fmt_float(wb.get("auroc"), 3)
        rank = wb.get("pooled_rank")
        rank_str = f"{rank}/200" if rank is not None else "—"
        pz = fmt_float(wb.get("pooled_z"), 2)

        # Parse Dolly metrics from markdown report if available
        report_md = runs_dir / eval_rel / f"{exp_name}_dolly_report.md"
        rouge_l = "—"
        rep3 = "—"
        kgw_z = "—"
        if report_md.exists():
            import re
            txt = report_md.read_text(encoding="utf-8", errors="ignore")
            m_r = re.search(r"ROUGE-L[^\n|]*\|\s*([0-9.]+)", txt)
            if m_r:
                rouge_l = m_r.group(1)
            m_rep = re.search(r"Seq-Rep-3[^\n|]*\|\s*([0-9.]+%?)", txt)
            if m_rep:
                rep3 = m_rep.group(1)
            m_z = re.search(r"(?:Mean\s+z|KGW\s+z)[^\n|]*\|\s*([-+0-9.]+)", txt, re.IGNORECASE)
            if m_z:
                kgw_z = m_z.group(1)

        lines.append(
            f"| `{exp_name}` | `{label}` | {tpr5} | {tpr1} | {auroc} | {rank_str} | {pz} | {rouge_l} | {rep3} | {kgw_z} |"
        )

    # Append Step 0 diagnostic if present
    diag_md = REPO_ROOT / "warmup_debias/00_diag_curvature/results/curvature_diag.md"
    if diag_md.exists():
        lines += ["", "---", "", diag_md.read_text(encoding="utf-8")]

    out_path = Path(args.output_md)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[Summary] Written to {out_path}", flush=True)


if __name__ == "__main__":
    main()
