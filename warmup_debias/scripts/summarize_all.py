#!/usr/bin/env python3
"""Aggregate all warmup_debias results (WM-Basin 100x450 + Dolly quality/KGW)."""

from __future__ import annotations

import argparse
import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]

EXPERIMENTS = [
    ("wd_d3f_01_vanilla", "01_vanilla_sft_ctrl", "01_vanilla_sft_ctrl/eval"),
    ("wd_d3f_02_poe_uncond", "02_prompt_blind_poe", "02_prompt_blind_poe/step2_poe_student/eval"),
    ("wd_d3f_03_lexical_sink", "03_local_lexical_sink", "03_local_lexical_sink/eval"),
    ("wd_d3f_04_cross_loss_sam", "04_cross_loss_sam", "04_cross_loss_sam/eval"),
    ("wd_d3f_05_curv_adamw", "05_curvature_damped_adamw", "05_curvature_damped_adamw/eval"),
    ("wd_d3f_06_head_sam", "06_output_head_sam", "06_output_head_sam/eval"),
    ("wd_d3f_07_entropy_kl", "07_entropy_kl_anchor", "07_entropy_kl_anchor/eval"),
]


def parse_mw100_md(path: Path) -> dict[str, dict[str, str]]:
    """Parse markdown table from wm_basin/results/mw100_summary.md."""
    rows: dict[str, dict[str, str]] = {}
    if not path.exists():
        return rows
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        if not line.startswith("| `"):
            continue
        cols = [c.strip().strip("`").replace("**", "") for c in line.strip("|").split("|")]
        if len(cols) >= 9:
            rows[cols[0]] = {
                "tpr10": cols[1],
                "tpr5": cols[2],
                "tpr1": cols[3],
                "auroc": cols[4],
                "rank": cols[5],
                "p_rank": cols[6],
                "z": cols[7],
                "s_k": cols[8],
            }
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-dir", type=str, default=str(REPO_ROOT / "checkpoints/warmup_debias_delta3_fp32"))
    parser.add_argument("--output-md", type=str, default=str(REPO_ROOT / "warmup_debias/OVERNIGHT_RESULTS.md"))
    args = parser.parse_args()

    runs_dir = Path(args.runs_dir)
    mw_rows = parse_mw100_md(REPO_ROOT / "wm_basin/results/mw100_summary.md")

    lines = [
        "# Warmup Debiasing Results — fp32 Master Weights (KGW $\\gamma=0.5, \\delta=3.0$)",
        "",
        "> 理想目标：**`TPR@5%FPR` $\\to 0\\%$**，**`AUROC` 贴近 `0.50`（无反向过冲）**，且 **`ROUGE-L` 不降、`Seq-Rep-3` 不升**。",
        "",
        "| 实验 (`exp_name`) | 方法目录 | `TPR@5%FPR` | `TPR@1%FPR` | `AUROC` | `Pooled Rank` | `Pooled z` | `S(k*)` | Dolly `ROUGE-L` | `Seq-Rep-3` | Dolly KGW `z` |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for exp_name, label, eval_rel in EXPERIMENTS:
        wb = mw_rows.get(exp_name, {})
        tpr5 = wb.get("tpr5", "—")
        tpr1 = wb.get("tpr1", "—")
        auroc = wb.get("auroc", "—")
        rank_str = wb.get("rank", "—")
        pz = wb.get("z", "—")
        sk = wb.get("s_k", "—")

        report_md = runs_dir / eval_rel / f"{exp_name}_dolly_report.md"
        rouge_l = "—"
        rep3 = "—"
        kgw_z = "—"
        if report_md.exists():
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
            f"| `{exp_name}` | `{label}` | {tpr5} | {tpr1} | {auroc} | {rank_str} | {pz} | {sk} | {rouge_l} | {rep3} | {kgw_z} |"
        )

    out_path = Path(args.output_md)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[Summary] Written to {out_path}", flush=True)


if __name__ == "__main__":
    main()
