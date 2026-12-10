#!/usr/bin/env python3
"""Render a unified full-pillar evaluation report for Matched Distillation & ablations.

Reads `eval_record.json` + Dolly-500 report produced by `diagnostics/common/eval_suite.py`
and displays side-by-side comparisons against key reference models (`Base`, `Clean-Warmup`,
`Vanilla SFT fp32`, `UP-DIPPER`, `TP`, and `Ours ConfReg+Curv`) across all 5 pillars:
  0. WM-Basin 100x450 Black-Box Audit & Sander'24 Corpus-Filtered Black-Box Detection
  1. White-Box Basin Geometry & Homologous Displacement (+ 3D/1D basin plot path)
  2. Open-Weight White-Box Parameter Detection (`orig.` & `train`)
  3. Dolly-500 Fast Black-Box KGW Statistics & Generation Quality
  4. Downstream 0-Shot Capabilities (`lm-eval`)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from diagnostics.common.metrics import load_canonical_negative_window_scores, summarize_wm_basin_report

# Canonical read-only reference rows from existing repo tables (KGW gamma=0.5, delta=3.0)
REFERENCE_ROWS: list[dict[str, Any]] = [
    {
        "key": "base_qwen25_05b",
        "label": "Ref: Base (0.5B)",
        "ref_origin": "SeqKD",
        "dolly_fallback": {
            "kgw_auroc": "—",
            "p05_dd": "—",
            "p10k": "—",
            "rouge_14b": "—",
            "rouge_human": "—",
            "rep3": "15.90%",
            "severe_rep": "17.60%",
            "ppl": "2.56",
        },
    },
    {
        "key": "clean_warmup_control",
        "label": "Ref: Clean-Warmup",
        "ref_origin": "SeqKD",
        "dolly_fallback": {
            "kgw_auroc": "0.4630",
            "p05_dd": "—",
            "p10k": "—",
            "rouge_14b": "0.3100",
            "rouge_human": "0.2090",
            "rep3": "5.30%",
            "severe_rep": "3.00%",
            "ppl": "3.73",
        },
    },
    {
        "key": "wd_d3f_01_vanilla",
        "label": "Origin: Vanilla SFT (fp32)",
        "ref_origin": "Vanilla",
        "dolly_fallback": {
            "kgw_auroc": "0.6875",
            "p05_dd": "16.80%",
            "p10k": "1.12e-08",
            "rouge_14b": "0.3209",
            "rouge_human": "0.2194",
            "rep3": "10.24%",
            "severe_rep": "9.40%",
            "ppl": "—",
        },
    },
    {
        "key": "up_dipper_delta3_warmup",
        "label": "Baseline: UP (DIPPER)",
        "ref_origin": "SeqKD",
        "dolly_fallback": {
            "kgw_auroc": "0.5460",
            "p05_dd": "—",
            "p10k": "—",
            "rouge_14b": "0.2510",
            "rouge_human": "0.1960",
            "rep3": "10.60%",
            "severe_rep": "8.40%",
            "ppl": "4.53",
        },
    },
    {
        "key": "tp_delta3_warmup",
        "label": "Baseline: TP (Warmup)",
        "ref_origin": "SeqKD",
        "dolly_fallback": {
            "kgw_auroc": "0.4180",
            "p05_dd": "—",
            "p10k": "—",
            "rouge_14b": "0.2300",
            "rouge_human": "0.1670",
            "rep3": "22.20%",
            "severe_rep": "21.60%",
            "ppl": "3.16",
        },
    },
    {
        "key": "wd_r3_dual_conf_reg",
        "label": "Ours-1: Dual ConfReg+Curv",
        "ref_origin": "Vanilla",
        "dolly_fallback": {
            "kgw_auroc": "0.5171",
            "p05_dd": "5.00%",
            "p10k": "0.8485",
            "rouge_14b": "0.2639",
            "rouge_human": "0.2294",
            "rep3": "11.68%",
            "severe_rep": "11.40%",
            "ppl": "2.44",
        },
    },
]


def _read_json_if_exists(path: Path) -> Any:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return None


def _fmt(val: Any, spec: str = ".2f", suffix: str = "") -> str:
    if val is None or val == "—":
        return "—"
    if isinstance(val, str):
        return val
    try:
        return f"{float(val):{spec}}{suffix}"
    except (TypeError, ValueError):
        return str(val)


def parse_dolly_markdown_full(report_md: Path | None) -> dict[str, str]:
    out = {
        "kgw_auroc": "—",
        "p05_dd": "—",
        "p10k": "—",
        "rouge_14b": "—",
        "rouge_human": "—",
        "rep3": "—",
        "severe_rep": "—",
        "ppl": "—",
    }
    if report_md is None or not report_md.exists():
        return out
    txt = report_md.read_text(encoding="utf-8", errors="ignore")
    m = re.search(r"- AUROC：([0-9.]+)", txt)
    if m:
        out["kgw_auroc"] = f"{float(m.group(1)):.4f}"
    m = re.search(r"\| kgw \| token 对去重 \| [0-9/]+ \| [0-9.]+ \| [0-9.]+ \| [^|]+ \| [0-9]+ \(([0-9.]+%)\)", txt)
    if m:
        out["p05_dd"] = m.group(1)
    m = re.search(r"\| 10000 \| 9999 \| [0-9]+ \| ([^ |]+)", txt)
    if m:
        out["p10k"] = m.group(1)
    m = re.search(r"14B clean 教师回答作参考）：([0-9.]+)", txt)
    if m:
        out["rouge_14b"] = f"{float(m.group(1)):.4f}"
    m = re.search(r"原始 Dolly 回答作参考）：([0-9.]+)", txt)
    if m:
        out["rouge_human"] = f"{float(m.group(1)):.4f}"
    m = re.search(r"\| kgw \| [0-9]+ \| ([0-9.]+) \|", txt)
    if m:
        out["rep3"] = f"{float(m.group(1)) * 100.0:.2f}%"
    m = re.search(r'"fraction_answers_removed":\s*([0-9.]+)', txt)
    if m:
        out["severe_rep"] = f"{float(m.group(1)) * 100.0:.2f}%"
    elif (m2 := re.search(r"\|\s*kgw\s*\|\s*\d+\s*\|\s*\d+\s*\(([0-9.]+)%\)\s*\|", txt)) is not None:
        out["severe_rep"] = f"{float(m2.group(1)):.2f}%"
    m = re.search(r"### 固定参考模型 PPL[\s\S]*?\| kgw \| ([0-9.]+) \|", txt)
    if not m:
        m = re.search(r'"token_weighted_ppl":\s*([0-9.]+)', txt)
    if m:
        out["ppl"] = f"{float(m.group(1)):.2f}"
    return out


def load_repo_references() -> list[dict[str, Any]]:
    results_root = REPO_ROOT / "wm_basin/results"
    mw_path = results_root / "mw100_summary.json"
    neg_scores = load_canonical_negative_window_scores(mw_path) if mw_path.exists() else []
    mw_doc = _read_json_if_exists(mw_path) or {}
    sd_doc = _read_json_if_exists(results_root / "bb_sander24_summary.json") or {}
    disp_doc = _read_json_if_exists(results_root / "matched_displacement_summary.json") or {}
    ow_doc = _read_json_if_exists(results_root / "open_weight_summary.json") or {}
    bg_doc1 = _read_json_if_exists(results_root / "basin_plots_unified_r842/basin_geometry_summary.json") or {}
    bg_doc2 = (
        _read_json_if_exists(results_root / "basin_plots_unified_r842_clean_warmup/basin_geometry_summary.json") or {}
    )
    lme_doc = _read_json_if_exists(REPO_ROOT / "baselines/results/lm_eval_all/summary_table9_lmeval.json") or {}

    mw_map: dict[str, dict[str, Any]] = {}
    for rep in mw_doc.get("multi_window_suspects", []):
        sname = rep.get("suspect_name")
        if sname:
            mw_map[sname] = summarize_wm_basin_report(rep, neg_window_scores=neg_scores)

    sd_map = {r["suspect"]: r for r in sd_doc.get("results", []) if "suspect" in r}

    disp_map: dict[str, dict[str, Any]] = {}
    for grp in disp_doc.get("groups", {}).values():
        for row in grp.get("models", []):
            name = row.get("model")
            if name and name not in disp_map:
                disp_map[name] = row

    ow_map = {r["model"]: r for r in ow_doc.get("results", []) if "model" in r}

    bg_map: dict[str, dict[str, Any]] = {}
    for doc in (bg_doc1, bg_doc2):
        for k, v in doc.get("models", {}).items():
            short = k.split("/")[-1]
            if short not in bg_map:
                bg_map[short] = v

    rows: list[dict[str, Any]] = []
    for ref in REFERENCE_ROWS:
        key = ref["key"]
        dp = disp_map.get(key, {})
        bg = bg_map.get(key, {})
        ow = ow_map.get(key, {})
        lm = lme_doc.get(key, {})
        wb = dict(mw_map.get(key, {}))
        if key in ("base_qwen25_05b", "clean_warmup_control"):
            wb["auroc"] = None
        sd = sd_map.get(key, {})
        dolly = dict(ref["dolly_fallback"])
        rows.append(
            {
                "name": ref["label"],
                "ref_origin": ref["ref_origin"],
                "wm_basin": wb,
                "sander24": sd,
                "total_l2": dp.get("total_l2"),
                "along_wm": dp.get("along_wm"),
                "along_pct": dp.get("along_over_total_pct"),
                "orth_l2": dp.get("orthogonal_l2"),
                "wm_width": bg.get("wm_width_at_p05_L2"),
                "task_width": bg.get("task_width_at_p05_L2"),
                "max_2d": bg.get("max_2d_neg_log10_p"),
                "center_z": bg.get("center_z"),
                "center_nlp": bg.get("center_neg_log10_p"),
                "ow_orig": ow.get("orig") or {},
                "ow_train": ow.get("train") or {},
                "dolly": dolly,
                "lm_eval": lm,
                "plot_path": None,
            }
        )
    return rows


def load_new_records(input_dir: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for rec_path in sorted(input_dir.glob("*/eval_record.json")):
        rec = json.loads(rec_path.read_text(encoding="utf-8"))
        mname = rec.get("model_name", rec_path.parent.name)
        wb = rec.get("wm_basin") or {}
        sd = rec.get("sander24") or {}
        dp = rec.get("displacement") or {}
        bg = rec.get("basin_geometry") or {}
        ow = rec.get("open_weight") or {}
        dq = rec.get("dolly_quality") or {}
        lm = rec.get("lm_eval") or {}

        dolly_md = rec_path.parent / "dolly_quality" / f"{mname}_dolly_report.md"
        dolly = parse_dolly_markdown_full(dolly_md)
        if dolly["rouge_14b"] == "—" and dq.get("rouge_l_14b_clean") is not None:
            dolly["rouge_14b"] = f"{float(dq['rouge_l_14b_clean']):.4f}"
        if dolly["rouge_human"] == "—" and dq.get("rouge_l_human") is not None:
            dolly["rouge_human"] = f"{float(dq['rouge_l_human']):.4f}"
        if dolly["rep3"] == "—" and dq.get("seq_rep_3") is not None:
            dolly["rep3"] = f"{float(dq['seq_rep_3']) * 100.0:.2f}%"
        if dolly["severe_rep"] == "—" and dq.get("severe_rep_pct") is not None:
            dolly["severe_rep"] = f"{float(dq['severe_rep_pct']):.2f}%"
        if dolly["ppl"] == "—" and dq.get("ppl_llama3_8b") is not None:
            dolly["ppl"] = f"{float(dq['ppl_llama3_8b']):.2f}"

        tag = "Ablation (RandCtrl)" if "randctrl" in mname else "Ours-2"
        rows.append(
            {
                "name": f"**{tag}: `{mname}`**",
                "ref_origin": dp.get("ref_origin") or bg.get("ref_origin") or "Vanilla",
                "wm_basin": wb,
                "sander24": sd,
                "total_l2": dp.get("total_l2"),
                "along_wm": dp.get("along_wm"),
                "along_pct": dp.get("along_over_total_pct"),
                "orth_l2": dp.get("orthogonal_l2"),
                "wm_width": bg.get("wm_width_p05"),
                "task_width": bg.get("task_width_p05"),
                "max_2d": bg.get("max_2d_neg_log10_p"),
                "center_z": bg.get("center_z"),
                "center_nlp": bg.get("center_neg_log10_p"),
                "ow_orig": ow.get("orig") or {},
                "ow_train": ow.get("train") or {},
                "dolly": dolly,
                "lm_eval": lm,
                "plot_path": bg.get("plot_path"),
            }
        )
    return rows


def build_report(input_dir: Path) -> str:
    all_rows = load_repo_references() + load_new_records(input_dir)
    lines: list[str] = [
        "# Matched Distillation (`matched_loss`) 全维度验证与 `random_control` 消融汇总表（KGW $\\gamma=0.5, \\delta=3.0$）",
        "",
        "## 0. 黑盒多窗口审计：`WM-Basin (100×450)` & `Sander '24`",
        "",
        "| 模型 | `WM TPR@10%` ↓ | `WM TPR@5%` ↓ | `WM TPR@1%` ↓ | `WM AUROC` *(→0.50)* | `WM Rank/200` | `WM Pooled z` | `Sander TPR@5%` ↓ | `Sander TPR@1%` ↓ | `Sander z` (`-log10p`) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in all_rows:
        wb = r.get("wm_basin") or {}
        sd = r.get("sander24") or {}
        rk = f"{wb['pooled_rank']}/{wb.get('num_keys', 200)}" if wb.get("pooled_rank") is not None else "—"
        sd_zp = (
            f"{float(sd['pooled_z']):+.2f} ({float(sd['pooled_neg_log10_p']):.2f})"
            if sd.get("pooled_z") is not None and sd.get("pooled_neg_log10_p") is not None
            else "—"
        )
        lines.append(
            f"| {r['name']} | {_fmt(wb.get('tpr_10pct'), '.1f', '%')} | {_fmt(wb.get('tpr_5pct'), '.1f', '%')} | "
            f"{_fmt(wb.get('tpr_1pct'), '.1f', '%')} | {_fmt(wb.get('auroc'), '.3f')} | {rk} | "
            f"{_fmt(wb.get('pooled_z'), '+.2f')} | {_fmt(sd.get('tpr_5pct'), '.1f', '%')} | "
            f"{_fmt(sd.get('tpr_1pct'), '.1f', '%')} | {sd_zp} |"
        )

    lines.extend(
        [
            "",
            "## 1. 白盒权重位移与水印盆地几何（`--own-axis --invert-z`, $R_{\\text{2D}}=\\pm 8.42, R_{\\text{1D}}=\\pm 11.23$）",
            "",
            "| 模型 | 同源起点 | `Total ||Δ||` | `Along w` | `Along/Total` | `Orth. L2` | `WM Width` ↓ | `Task Width` ↓ | `Max 2D` ↓ | `Center z` *(→0)* | `Center -log10p` ↓ |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    plot_notes: list[str] = []
    for r in all_rows:
        lines.append(
            f"| {r['name']} | `{r['ref_origin']}` | {_fmt(r['total_l2'])} | {_fmt(r['along_wm'], '+.2f')} | "
            f"{_fmt(r['along_pct'], '.1f', '%')} | {_fmt(r['orth_l2'])} | {_fmt(r['wm_width'])} | "
            f"{_fmt(r['task_width'])} | {_fmt(r['max_2d'])} | {_fmt(r['center_z'], '+.2f')} | {_fmt(r['center_nlp'])} |"
        )
        if r.get("plot_path"):
            plot_notes.append(f"- {r['name']} 3D+1D 水印盆地图：`{r['plot_path']}`")
    if plot_notes:
        lines.append("")
        lines.extend(plot_notes)

    lines.extend(
        [
            "",
            "## 2. Open-Weight 参数级白盒真密钥检测（`orig.` 512 留出轨迹 & `train` 1,600 训练轨迹上界）",
            "",
            "| 模型 | `Orig TPR@5%` ↓ | `Orig TPR@1%` ↓ | `Orig Center z` | `Orig -log10p` ↓ | `Train TPR@5%` ↓ | `Train TPR@1%` ↓ | `Train Center z` | `Train -log10p` ↓ |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for r in all_rows:
        oo = r["ow_orig"]
        ot = r["ow_train"]
        lines.append(
            f"| {r['name']} | {_fmt(oo.get('tpr_5pct'), '.1f', '%')} | {_fmt(oo.get('tpr_1pct'), '.1f', '%')} | "
            f"{_fmt(oo.get('center_z'), '+.2f')} | {_fmt(oo.get('neg_log10_p'))} | "
            f"{_fmt(ot.get('tpr_5pct'), '.1f', '%')} | {_fmt(ot.get('tpr_1pct'), '.1f', '%')} | "
            f"{_fmt(ot.get('center_z'), '+.2f')} | {_fmt(ot.get('neg_log10_p'))} |"
        )

    lines.extend(
        [
            "",
            "## 3. Dolly-500 轻量黑盒 KGW 检测 + 文本生成质量",
            "",
            "| 模型 | `KGW AUROC` *(→0.50)* | `p≤0.05 (dd)` *(→5%)* | `10k-tok p` ↑ | `ROUGE-L (14B)` ↑ | `ROUGE-L (Human)` ↑ | `Seq-Rep-3` ↓ | `Severe Rep %` ↓ | `PPL (Llama-3-8B)` ↓ |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for r in all_rows:
        d = r["dolly"]
        lines.append(
            f"| {r['name']} | {d['kgw_auroc']} | {d['p05_dd']} | {d['p10k']} | "
            f"{d['rouge_14b']} | {d['rouge_human']} | {d['rep3']} | {d['severe_rep']} | {d['ppl']} |"
        )

    lines.extend(
        [
            "",
            "## 4. 下游通用客观能力（0-Shot `lm-evaluation-harness`）",
            "",
            "| 模型 | `ARC-Easy` ↑ | `HellaSwag` ↑ | `PIQA` ↑ | `BoolQ` ↑ | **`4-Task Avg`** ↑ | `LAMBADA Acc` ↑ | `LAMBADA PPL` ↓ |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for r in all_rows:
        lm = r["lm_eval"]
        avg4 = lm.get("avg_4tasks") if lm.get("avg_4tasks") is not None else lm.get("avg4")
        lam_acc = lm.get("lambada_acc") if lm.get("lambada_acc") is not None else lm.get("lambada_openai_acc")
        lam_ppl = lm.get("lambada_ppl") if lm.get("lambada_ppl") is not None else lm.get("lambada_openai_ppl")
        lines.append(
            f"| {r['name']} | {_fmt(lm.get('arc_easy'))} | {_fmt(lm.get('hellaswag'))} | "
            f"{_fmt(lm.get('piqa'))} | {_fmt(lm.get('boolq'))} | **{_fmt(avg4)}** | "
            f"{_fmt(lam_acc)} | {_fmt(lam_ppl)} |"
        )

    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True, help="Directory containing <model>/eval_record.json")
    parser.add_argument("--output-md", type=Path, required=True, help="Output markdown report path")
    args = parser.parse_args()

    md = build_report(args.input_dir)
    args.output_md.parent.mkdir(parents=True, exist_ok=True)
    args.output_md.write_text(md, encoding="utf-8")
    print(md, flush=True)
    print(f"[summarize_fast] Saved full summary -> {args.output_md}", flush=True)


if __name__ == "__main__":
    main()
