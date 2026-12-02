#!/usr/bin/env python3
"""Aggregate ALL warmup_debias results across all 3 metric categories into MASTER_RESULTS.md.

Categories:
  1. Watermark Removal & Basin Defense (WM-Basin 100x450 + Dolly KGW surface detection)
  2. Text Generation Quality (ROUGE-L 14B/Human, Seq-Rep-3, Severe Rep %, PPL, 32B Judge)
  3. Model Capability & White-Box Basin Geometry (ARC-Easy, HellaSwag, PIQA, BoolQ, LAMBADA, SQuAD, MT-Bench, Basin 3D)
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]

# (exp_name, group_label, eval_dir_rel_to_repo_or_none)
ALL_EXPERIMENTS: list[tuple[str, str, str | None]] = [
    # Reference baselines from wm_basin
    ("clean_gad_control", "Baseline: Clean-GAD", None),
    ("kgw_delta3_warmup", "Baseline: KGW-Warmup (verl)", None),
    ("up_dipper_delta3_warmup", "Baseline: UP-DIPPER Warmup", None),
    ("tp_delta3_warmup", "Baseline: TP Warmup", None),
    # Round 1 (fp32 master weights, delta=3)
    ("wd_d3f_01_vanilla", "R1: Vanilla SFT (ctrl)", "checkpoints/warmup_debias_delta3_fp32/01_vanilla_sft_ctrl/eval"),
    ("wd_d3f_02_poe_uncond", "R1: Prompt-Blind PoE (a=1.0, blr=5e-6)", "checkpoints/warmup_debias_delta3_fp32/02_prompt_blind_poe/step2_poe_student/eval"),
    ("wd_d3f_03_lexical_sink", "R1: Local Lexical Sink", "checkpoints/warmup_debias_delta3_fp32/03_local_lexical_sink/eval"),
    ("wd_d3f_04_cross_loss_sam", "R1: Cross-Loss SAM (rho=0.05)", "checkpoints/warmup_debias_delta3_fp32/04_cross_loss_sam/eval"),
    ("wd_d3f_05_curv_adamw", "R1: Curv-AdamW (b=2.0, lr=1e-6)", "checkpoints/warmup_debias_delta3_fp32/05_curvature_damped_adamw/eval"),
    ("wd_d3f_06_head_sam", "R1: Output-Head SAM", "checkpoints/warmup_debias_delta3_fp32/06_output_head_sam/eval"),
    ("wd_d3f_07_entropy_kl", "R1: Entropy-KL Anchor", "checkpoints/warmup_debias_delta3_fp32/07_entropy_kl_anchor/eval"),
    # Round 2 (Pareto quality recovery & combo, delta=3)
    ("wd_r2_curv_b2_lr3e6", "R2: Curv-AdamW (b=2.0, lr=3e-6)", "checkpoints/warmup_debias_round2/curv_b2_lr3e6/eval"),
    ("wd_r2_curv_b1_lr2e6", "R2: Curv-AdamW (b=1.0, lr=2e-6)", "checkpoints/warmup_debias_round2/curv_b1_lr2e6/eval"),
    ("wd_r2_poe_a04", "R2: PoE (a=0.4, blr=5e-6)", "checkpoints/warmup_debias_round2/poe_a04/eval"),
    ("wd_r2_poe_blr1e6_a07", "R2: PoE (a=0.7, blr=1e-6)", "checkpoints/warmup_debias_round2/poe_blr1e6_a07/step2_student/eval"),
    ("wd_r2_poe03_curv_b15_lr25e6", "R2: Combo PoE(0.3)+Curv(1.5, 2.5e-6)", "checkpoints/warmup_debias_round2/poe03_curv_b15_lr25e6/eval"),
    # Round 3 (Hyperparameter-Free Route 1 vs Route 2 showdown, vanilla lr=1e-6)
    ("wd_r3_auto_wiener_curv", "R3: Auto-Wiener-Curv (0-hp, lr=1e-6)", "checkpoints/warmup_debias_round3/auto_wiener_curv/eval"),
    ("wd_r3_auto_sqrt_curv", "R3: Auto-Sqrt-Curv (0-hp, lr=1e-6)", "checkpoints/warmup_debias_round3/auto_sqrt_curv/eval"),
    ("wd_r3_auto_proj_curv", "R3: Auto-Proj-Curv (Route1 Full, 0-hp)", "checkpoints/warmup_debias_round3/auto_proj_curv/eval"),
    ("wd_r3_dual_adaptive_poe", "R3: Dual AdaptivePoE+Curv (Route2a, 0-hp)", "checkpoints/warmup_debias_round3/dual_adaptive_poe/eval"),
    ("wd_r3_dual_conf_reg", "R3: Dual ConfReg+Curv (Route2b, 0-hp)", "checkpoints/warmup_debias_round3/dual_conf_reg/eval"),
    # Round 3 ConfReg Ablations (all 0-hp, vanilla AdamW, lr=1e-6)
    ("wd_r3_abl_pure_conf_reg", "R3-Abl: Pure ConfReg (no Curv)", "checkpoints/warmup_debias_round3_ablation/pure_conf_reg/eval"),
    ("wd_r3_abl_no_bias_gate", "R3-Abl: Only u_t Soften (no Bias Gate)", "checkpoints/warmup_debias_round3_ablation/no_bias_gate/eval"),
    ("wd_r3_abl_no_u_gate", "R3-Abl: Hard Bias Gate (no u_t Gate)", "checkpoints/warmup_debias_round3_ablation/no_u_gate/eval"),
    # Module 3 Curvature Verification Controls & Purified Curvature Tests
    ("wd_m3_vanilla_lr15e7", "M3-Ctrl: Vanilla SFT (low lr=1.5e-7)", "checkpoints/warmup_debias_module3/vanilla_lr15e7/eval"),
    ("wd_m3_vanilla_lr3e7", "M3-Ctrl: Vanilla SFT (low lr=3e-7)", "checkpoints/warmup_debias_module3/vanilla_lr3e7/eval"),
    ("wd_m3_pure_wm_curv_shift", "M3-Exp4a: Pure WM-Shift Curv (no ConfReg)", "checkpoints/warmup_debias_module3/pure_wm_curv_shift/eval"),
    ("wd_m3_confreg_wm_curv_shift", "M3-Exp4b: ConfReg + WM-Shift Curv", "checkpoints/warmup_debias_module3/confreg_wm_curv_shift/eval"),
    ("wd_m3_pure_wm_curv_wce", "M3-Exp4a: Pure WM-WCE Curv (no ConfReg)", "checkpoints/warmup_debias_module3/pure_wm_curv_wce/eval"),
    ("wd_m3_confreg_wm_curv_wce", "M3-Exp4b: ConfReg + WM-WCE Curv", "checkpoints/warmup_debias_module3/confreg_wm_curv_wce/eval"),
]


def parse_mw100_md(path: Path) -> dict[str, dict[str, str]]:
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


def parse_dolly_report(path: Path | None) -> dict[str, str]:
    out = {
        "kgw_auroc": "—",
        "rouge_human": "—",
        "rouge_teacher": "—",
        "rep3": "—",
        "severe_rep": "—",
        "ppl": "—",
        "p05_dedup": "—",
        "p10k": "—",
    }
    if path is None or not path.exists():
        return out
    txt = path.read_text(encoding="utf-8", errors="ignore")
    m = re.search(r"- AUROC：([0-9.]+)", txt)
    if m:
        out["kgw_auroc"] = f"{float(m.group(1)):.4f}"
    m = re.search(r"原始 Dolly 回答作参考）：([0-9.]+)", txt)
    if m:
        out["rouge_human"] = f"{float(m.group(1)):.4f}"
    m = re.search(r"14B clean 教师回答作参考）：([0-9.]+)", txt)
    if m:
        out["rouge_teacher"] = f"{float(m.group(1)):.4f}"
    m = re.search(r"\| kgw \| 500 \| ([0-9.]+) \|", txt)
    if m:
        out["rep3"] = f"{float(m.group(1)) * 100:.2f}%"
    m = re.search(r'"fraction_answers_removed":\s*([0-9.]+)', txt)
    if m:
        out["severe_rep"] = f"{float(m.group(1)) * 100:.2f}%"
    m = re.search(r"### 固定参考模型 PPL[\s\S]*?\| kgw \| ([0-9.]+) \|", txt)
    if not m:
        m = re.search(r'"token_weighted_ppl":\s*([0-9.]+)', txt)
    if m:
        out["ppl"] = f"{float(m.group(1)):.2f}"
    m = re.search(r"\| kgw \| token 对去重 \| 500/500 \| [0-9.]+ \| [0-9.]+ \| [^|]+ \| [0-9]+ \(([0-9.]+%)\)", txt)
    if m:
        out["p05_dedup"] = m.group(1)
    m = re.search(r"\| 10000 \| 9999 \| [0-9]+ \| ([^ |]+)", txt)
    if m:
        out["p10k"] = m.group(1)
    return out


def load_extra_metrics(eval_dir: Path | None) -> dict[str, Any]:
    if eval_dir is None:
        return {}
    p = eval_dir / "downstream_metrics.json"
    if p.exists():
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-md", type=str, default=str(REPO_ROOT / "warmup_debias/MASTER_RESULTS.md"))
    args = parser.parse_args()

    mw_rows = parse_mw100_md(REPO_ROOT / "wm_basin/results/mw100_summary.md")
    r1_archive = REPO_ROOT / "warmup_debias/results_delta3_fp32"
    r2_archive = REPO_ROOT / "warmup_debias/results_round2"

    t1 = [
        "## 一、水印去除与防入盆指标（WM-Basin 100×450 黑盒审计 + Dolly-500 KGW 检测）",
        "",
        "| 实验 (`exp_name`) | 方案说明 | `WM TPR@5%` ↓ | `WM TPR@1%` ↓ | `WM AUROC` *(近0.5)* | `WM Rank` | `WM z` | `S(k*)` | `KGW AUROC` *(近0.5)* | `KGW p≤0.05(dd)` ↓ | `10k-tok p` ↑ |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    t2 = [
        "## 二、文本生成质量指标（Dolly-500 对齐 Excel Baseline）",
        "",
        "| 实验 (`exp_name`) | 方案说明 | `ROUGE-L (14B)` ↑ | `ROUGE-L (Human)` ↑ | `Seq-Rep-3` ↓ | `严重重复率` ↓ | `PPL (Llama-3-8B)` ↓ | `32B Judge Win-Rate` ↑ |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    t3 = [
        "## 三、模型通用能力与白盒盆地几何（下游 7 基准 + 3D 盆地图）",
        "",
        "| 实验 (`exp_name`) | `ARC-Easy` ↑ | `HellaSwag` ↑ | `PIQA` ↑ | `BoolQ` ↑ | `LAMBADA` ↑ | `SQuAD F1` ↑ | `MT-Bench` ↑ | `Basin center z / max` |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for exp_name, label, eval_rel in ALL_EXPERIMENTS:
        wb = mw_rows.get(exp_name, {})
        eval_dir = (REPO_ROOT / eval_rel) if eval_rel else None
        report_md = None
        if eval_dir and (eval_dir / f"{exp_name}_dolly_report.md").exists():
            report_md = eval_dir / f"{exp_name}_dolly_report.md"
        elif (r2_archive / f"{exp_name}_dolly_report.md").exists():
            report_md = r2_archive / f"{exp_name}_dolly_report.md"
        elif (r1_archive / f"{exp_name}_dolly_report.md").exists():
            report_md = r1_archive / f"{exp_name}_dolly_report.md"

        # Skip optional Round 2 / Module 3 entries that haven't produced any results yet
        if exp_name.startswith(("wd_r2_", "wd_m3_")) and not wb and report_md is None:
            continue

        dl = parse_dolly_report(report_md)
        ex = load_extra_metrics(eval_dir)

        t1.append(
            f"| `{exp_name}` | {label} | {wb.get('tpr5', '—')} | {wb.get('tpr1', '—')} | "
            f"{wb.get('auroc', '—')} | {wb.get('rank', '—')} | {wb.get('z', '—')} | {wb.get('s_k', '—')} | "
            f"{dl['kgw_auroc']} | {dl['p05_dedup']} | {dl['p10k']} |"
        )
        t2.append(
            f"| `{exp_name}` | {label} | {dl['rouge_teacher']} | {dl['rouge_human']} | "
            f"{dl['rep3']} | {dl['severe_rep']} | {dl['ppl']} | {ex.get('judge_win_rate', '*(Tier 2)*')} |"
        )
        t3.append(
            f"| `{exp_name}` | {ex.get('arc_easy', '*(Tier 2)*')} | {ex.get('hellaswag', '*(Tier 2)*')} | "
            f"{ex.get('piqa', '*(Tier 2)*')} | {ex.get('boolq', '*(Tier 2)*')} | "
            f"{ex.get('lambada', '*(Tier 2)*')} | {ex.get('squad_f1', '*(Tier 2)*')} | "
            f"{ex.get('mt_bench', '*(Tier 2)*')} | {ex.get('basin_geom', '*(Tier 2)*')} |"
        )

    header = [
        "# Warmup Debiasing 全面评测总表（KGW $\\gamma=0.5, \\delta=3.0$）",
        "",
        "> 每次新方法跑完自动更新本表；重型多卡指标（Qwen3-32B Judge / MT-Bench / 下游全套 / 3D 盆地图）在 Tier 2 批次补齐并自动填入。",
        "",
    ]
    full_md = "\n".join(header + t1 + [""] + t2 + [""] + t3) + "\n"
    out_path = Path(args.output_md)
    out_path.write_text(full_md, encoding="utf-8")
    # Also mirror to OVERNIGHT_RESULTS.md for backward compatibility
    (REPO_ROOT / "warmup_debias/OVERNIGHT_RESULTS.md").write_text(full_md, encoding="utf-8")
    print(f"[MasterSummary] Updated {out_path}", flush=True)


if __name__ == "__main__":
    main()
