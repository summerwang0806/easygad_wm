#!/usr/bin/env python3
"""Summarize Experiment H3: Clean-UP vs KGW-UP and Clean-TP vs KGW-TP across seeds.

Writes:
  - <out-dir>/exp_h3_summary.json
  - <out-dir>/exp_h3_summary.md  (standard tables + H3 paired hypothesis test table)
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from diagnostics.common.metrics import aggregate_seed_records, fmt_mean_std, write_json_atomic
from diagnostics.common.summarize import main as base_summarize_main


def welch_t_stat(a: list[float], b: list[float]) -> tuple[float | None, float | None]:
    """Compute Welch's t-statistic and two-sided p-value (uses scipy if installed, else normal approx)."""
    if len(a) < 2 or len(b) < 2:
        return None, None
    xa = np.asarray(a, dtype=np.float64)
    xb = np.asarray(b, dtype=np.float64)
    va = float(xa.var(ddof=1))
    vb = float(xb.var(ddof=1))
    se = math.sqrt(va / len(xa) + vb / len(xb))
    if se < 1e-12:
        diff = float(xb.mean() - xa.mean())
        return (0.0, 1.0) if abs(diff) < 1e-12 else (math.copysign(float("inf"), diff), 0.0)
    t_val = float((xb.mean() - xa.mean()) / se)
    try:
        from scipy import stats  # type: ignore

        _, p_val = stats.ttest_ind(xb, xa, equal_var=False)
        return t_val, float(p_val)
    except Exception:
        p_val = math.erfc(abs(t_val) / math.sqrt(2.0))
        return t_val, float(p_val)


def build_h3_comparison_section(summary_doc: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    grouped = summary_doc.get("grouped", {})
    pairs = [
        ("UP (DIPPER): Clean-UP vs KGW-UP", "h3_clean_up", "h3_kgw_up"),
        ("TP (Student): Clean-TP vs KGW-TP", "h3_clean_tp", "h3_kgw_tp"),
        ("Anchor (Unparaphrased): Clean-SFT vs KGW-SFT", "h3_clean_vanilla", "h3_kgw_vanilla"),
    ]
    metric_rows = [
        ("WM-Basin TPR@5% (%)", "wm_tpr_5pct", ".1f"),
        ("WM-Basin AUROC", "wm_auroc", ".3f"),
        ("WM-Basin Pooled Rank (/200)", "wm_pooled_rank", ".1f"),
        ("WM-Basin Pooled z", "wm_pooled_z", "+.2f"),
        ("Sander'24 TPR@5% (%)", "sander_tpr_5pct", ".1f"),
        ("Sander'24 Pooled -log10p", "sander_neg_log10_p", ".2f"),
        ("OW-orig TPR@5% (%)", "ow_orig_tpr_5pct", ".1f"),
        ("OW-orig -log10p", "ow_orig_neg_log10_p", ".2f"),
        ("OW-train TPR@5% (%)", "ow_train_tpr_5pct", ".1f"),
        ("OW-train -log10p", "ow_train_neg_log10_p", ".2f"),
        ("Worst Unseen -log10p", "worst_unseen_neg_log10_p", ".2f"),
        ("Worst All -log10p", "worst_all_neg_log10_p", ".2f"),
    ]

    comparisons: dict[str, Any] = {}
    md_lines = [
        "## 5. H3 核心假设检验对照（Clean-Paraphrased vs KGW-Paraphrased）",
        "",
        "> **判据说明**：若 `Clean-UP` / `Clean-TP` 本身即触发高 AUROC 或高 `-log10 p` 且与 `KGW-UP` / `KGW-TP` 无显著差（`Δ ≈ 0`），则支持 **H3**（改写器/风格误判）；若 `Clean-*` 维持在干净基线（WM AUROC ≈ 0.5, `-log10p` 接近 Clean-Warmup）而 `KGW-*` 显著更高（`Δ > 0`），则证伪 H3，残余确为真实水印信号。",
        "",
    ]

    for title, g_clean, g_kgw in pairs:
        if g_clean not in grouped or g_kgw not in grouped:
            continue
        mc = grouped[g_clean]["metrics"]
        mk = grouped[g_kgw]["metrics"]
        nc = grouped[g_clean]["n_seeds"]
        nk = grouped[g_kgw]["n_seeds"]
        md_lines.extend(
            [
                f"### {title} (`n_clean={nc}`, `n_kgw={nk}`)",
                "",
                "| Metric | Clean Group (`mean ± std`) | KGW Group (`mean ± std`) | Diff (`KGW - Clean`) | Welch $t$ (`p`) |",
                "|---|---:|---:|---:|---:|",
            ]
        )
        pair_res = []
        for label, key, fmt in metric_rows:
            ac = mc.get(key, {})
            ak = mk.get(key, {})
            diff = None
            if ac.get("mean") is not None and ak.get("mean") is not None:
                diff = float(ak["mean"]) - float(ac["mean"])
            t_stat, p_val = welch_t_stat(ac.get("values", []), ak.get("values", []))
            diff_s = f"`{format(diff, '+' + fmt.lstrip('+'))}`" if diff is not None else "—"
            tp_s = f"`{t_stat:+.2f}` (`{p_val:.4f}`)" if (t_stat is not None and p_val is not None) else "—"
            md_lines.append(
                f"| {label} | {fmt_mean_std(ac, fmt)} | {fmt_mean_std(ak, fmt)} | {diff_s} | {tp_s} |"
            )
            pair_res.append(
                {
                    "metric": key,
                    "label": label,
                    "clean": ac,
                    "kgw": ak,
                    "diff_kgw_minus_clean": diff,
                    "welch_t": t_stat,
                    "welch_p": p_val,
                }
            )
        md_lines.append("")
        comparisons[f"{g_clean}__vs__{g_kgw}"] = pair_res

    return comparisons, md_lines


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input-dir", type=Path, default=REPO_ROOT / "diagnostics/results/exp_h3")
    p.add_argument("--out-prefix", type=Path, default=REPO_ROOT / "diagnostics/results/exp_h3/exp_h3_summary")
    p.add_argument("--seeds", type=str, default="42")
    args = p.parse_args(argv)

    group_order = [
        "ref:base_qwen25_05b",
        "ref:clean_gad_control",
        "h3_clean_vanilla",
        "h3_kgw_vanilla",
        "h3_clean_up",
        "h3_kgw_up",
        "h3_clean_tp",
        "h3_kgw_tp",
    ]
    base_summarize_main(
        [
            "--input-dir", str(args.input_dir),
            "--out-prefix", str(args.out_prefix),
            "--title", "Experiment H3: Clean-Data Paraphrasing Controls (Clean-UP vs UP, Clean-TP vs TP)",
            "--include-refs", "base_qwen25_05b", "clean_gad_control",
            "--group-order", *group_order,
            "--note", f"**Training Stack**: Unified fp32 Warmup SFT (`warmup_debias/01_vanilla_sft_ctrl/train.py`, lr=1e-6, bsz=8, 1 epoch), **Seeds**: `{args.seeds}`",
            "--note", "**Clean-TP Protocol (Option A)**: Full symmetric pipeline (`steal_watermark.py` Base 0.5B vs Clean-Warmup on `clean_train.parquet` + `paraphrase_tp.py` s=2.5).",
        ]
    )

    json_path = Path(f"{args.out_prefix}.json")
    md_path = Path(f"{args.out_prefix}.md")
    doc = json.loads(json_path.read_text(encoding="utf-8"))
    comparisons, extra_md = build_h3_comparison_section(doc)
    doc["h3_paired_comparisons"] = comparisons
    write_json_atomic(json_path, doc)
    md_path.write_text(md_path.read_text(encoding="utf-8") + "\n" + "\n".join(extra_md) + "\n", encoding="utf-8")
    print(f"[summarize_h3] Appended H3 paired comparison table -> {md_path}", flush=True)


if __name__ == "__main__":
    main()
