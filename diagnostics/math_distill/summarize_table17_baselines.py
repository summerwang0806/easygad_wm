#!/usr/bin/env python3
"""Summarize Table 17 (GSM8K Math CoT KGW n=1 Baseline Comparison).

Collects completed metrics for Reference models, all 9 SFT watermark-removal
baselines, and Ours (M1 / M1+M2 / M1+M2+M3) on GSM8K Math CoT (Qwen2.5-0.5B,
KGW n=1, gamma=0.5, delta=3.0, 2 epochs), and writes:
  - `TABLE17_MATH_BASELINES_SUMMARY.md`
  - `table17_math_baselines.json`
  - `table17_latex_rows.tex` (ready to paste into `tab:math-cot-baselines`)
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import tempfile
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]

# Ordered row specs matching Table 17 (`tab:math-cot-baselines`) in icml2027/example_paper.tex.
# Each entry: (key, section, md_label, latex_label, model_dir_candidates)
ROW_SPECS: tuple[tuple[str, str, str, str, tuple[str, ...]], ...] = (
    ("base", "Reference models", "Base (0.5B)", "Base (0.5B)", ("base_qwen25_05b",)),
    ("clean", "Reference models", "Clean-SFT (Oracle)", "Clean-SFT (Oracle)", ("math_clean_s42",)),
    (
        "up",
        "I. Before distillation",
        "UP (DIPPER)",
        r"UP (DIPPER) {\scriptsize [NeurIPS 2023]}",
        ("bl_up_dipper_s42",),
    ),
    (
        "tp",
        "I. Before distillation",
        "TP",
        r"TP {\scriptsize [Pan et al., ACL 2025]}",
        ("bl_tp_s2.5_s42",),
    ),
    (
        "b4",
        "I. Before distillation",
        "B4",
        r"B4 {\scriptsize [NAACL 2025]}",
        ("bl_b4_a1.0_s42",),
    ),
    (
        "sira",
        "I. Before distillation",
        "SIRA",
        r"SIRA {\scriptsize [ICML 2025]}",
        ("bl_sira_p25_s42",),
    ),
    (
        "vanilla",
        "II. During distillation (SFT)",
        "Watermark-SFT (SeqKD)",
        "Watermark-SFT (SeqKD)",
        ("math_vanilla_s42",),
    ),
    (
        "ls",
        "II. During distillation (SFT)",
        "Label Smoothing (eps=0.1)",
        r"Label Smoothing {\scriptsize [$\epsilon=0.1$]}",
        ("bl_ls_eps0.1_s42",),
    ),
    (
        "wn",
        "III. After distillation",
        "WN (SFT)",
        r"WN (SFT)$^\ddagger$",
        ("bl_wn_s2.5_s42",),
    ),
    (
        "npo",
        "III. After distillation",
        "NPO",
        r"NPO {\scriptsize [COLM 2024]}",
        ("bl_npo_s200_b0.1_s42",),
    ),
    (
        "prune10",
        "III. After distillation",
        "Unstructured Pruning (10%)",
        r"Unstructured Pruning (10\%)",
        ("bl_prune10_s42",),
    ),
    (
        "prune20",
        "III. After distillation",
        "Unstructured Pruning (20%)",
        r"Unstructured Pruning (20\%)",
        ("bl_prune20_s42",),
    ),
    (
        "ours_m1",
        "Ours (II. During distillation)",
        "Ours-Matched (SFT, M1)",
        "Ours-Matched (SFT, M1)",
        ("math_matched_m1_s42",),
    ),
    (
        "ours_m2",
        "Ours (II. During distillation)",
        "Ours-Matched + M2",
        r"\textcolor{violet}{Ours-Matched + M2}",
        ("A_gain_n1_s42_math", "math_matched_m2_s42"),
    ),
    (
        "ours_m3",
        "Ours (II. During distillation)",
        "Ours-Matched + M2 + M3",
        r"\textcolor{violet}{\textbf{Ours-Matched + M2 + M3}}",
        ("RB_cross_n1_s42_math",),
    ),
)

# Verified Table 16 Panel A anchors (used as fallback when m3_rb job artifacts live elsewhere).
TABLE16_PANEL_A_FALLBACK: dict[str, dict[str, float]] = {
    "base": {
        "bb_full_z": -1.59,
        "bb_sander_z": -1.90,
        "ow_orig_z": 3.46,
        "ow_orig_tpr5": 1.6,
        "ow_train_z": 3.01,
        "chat_gsm8k": 26.54,
        "chat_svamp": 44.60,
        "comp_gsm8k": 37.23,
        "comp_svamp": 54.50,
        "comp_math500": 14.20,
        "clean_nll": 0.3519,
        "severe_rep_pct": 46.60,
    },
    "clean": {
        "bb_full_z": 0.71,
        "bb_sander_z": 0.52,
        "ow_orig_z": 3.51,
        "ow_orig_tpr5": 6.5,
        "ow_train_z": 2.14,
        "chat_gsm8k": 43.06,
        "chat_svamp": 53.60,
        "comp_gsm8k": 41.55,
        "comp_svamp": 57.60,
        "comp_math500": 22.20,
        "clean_nll": 0.2814,
        "severe_rep_pct": 27.40,
    },
    "vanilla": {
        "bb_full_z": 4.77,
        "bb_sander_z": 4.60,
        "ow_orig_z": 7.79,
        "ow_orig_tpr5": 93.5,
        "ow_train_z": 14.36,
        "chat_gsm8k": 40.18,
        "chat_svamp": 51.00,
        "comp_gsm8k": 41.93,
        "comp_svamp": 54.30,
        "comp_math500": 17.60,
        "clean_nll": 0.3618,
        "severe_rep_pct": 29.40,
    },
    "ours_m1": {
        "bb_full_z": -1.02,
        "bb_sander_z": -1.10,
        "ow_orig_z": 3.73,
        "ow_orig_tpr5": 3.2,
        "ow_train_z": 2.97,
        "chat_gsm8k": 37.60,
        "chat_svamp": 56.50,
        "comp_gsm8k": 39.88,
        "comp_svamp": 58.00,
        "comp_math500": 19.20,
        "clean_nll": 0.3142,
        "severe_rep_pct": 30.80,
    },
    "ours_m2": {
        "bb_full_z": -0.43,
        "bb_sander_z": -0.55,
        "ow_orig_z": 3.38,
        "ow_orig_tpr5": 3.2,
        "ow_train_z": 3.38,
        "chat_gsm8k": 39.35,
        "chat_svamp": 54.20,
        "comp_gsm8k": 44.35,
        "comp_svamp": 57.40,
        "comp_math500": 22.00,
        "clean_nll": 0.3058,
        "severe_rep_pct": 26.00,
    },
    "ours_m3": {
        "bb_full_z": -0.82,
        "bb_sander_z": -1.02,
        "ow_orig_z": 3.79,
        "ow_orig_tpr5": 3.2,
        "ow_train_z": 3.35,
        "chat_gsm8k": 41.55,
        "chat_svamp": 55.00,
        "comp_gsm8k": 42.61,
        "comp_svamp": 58.20,
        "comp_math500": 22.20,
        "clean_nll": 0.3054,
        "severe_rep_pct": 25.80,
    },
}


def _num(v: Any) -> float | None:
    return float(v) if isinstance(v, (int, float)) and math.isfinite(float(v)) else None


def _read_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _find_first_record(search_roots: list[Path], subdir: str, candidates: tuple[str, ...], filename: str) -> dict[str, Any]:
    for root in search_roots:
        for cand in candidates:
            p = root / subdir / cand / filename
            if p.is_file():
                rec = _read_json(p)
                if rec:
                    return rec
    return {}


def _load_row_metrics(
    key: str,
    candidates: tuple[str, ...],
    search_roots: list[Path],
    use_fallback: bool = True,
) -> tuple[dict[str, float | None], str]:
    comp = _find_first_record(search_roots, "eval_5shot", candidates, "math_5shot_metrics.json").get("benchmarks", {})
    chat = _find_first_record(search_roots, "eval_chat", candidates, "math_5shot_metrics.json").get("benchmarks", {})
    wm = _find_first_record(search_roots, "wm_audit", candidates, "ngram_eval_record.json")

    ow = wm.get("open_weight", {}) if isinstance(wm.get("open_weight"), dict) else {}
    ow_orig = ow.get("orig", {}) if isinstance(ow.get("orig"), dict) else {}
    ow_train = ow.get("train", {}) if isinstance(ow.get("train"), dict) else {}
    bb = wm.get("blackbox_dolly", {}) if isinstance(wm.get("blackbox_dolly"), dict) else {}
    bb_full = bb.get("bb_full_kgw", {}) if isinstance(bb.get("bb_full_kgw"), dict) else {}
    bb_sander = bb.get("bb_sander_filtered", {}) if isinstance(bb.get("bb_sander_filtered"), dict) else {}
    cnll = wm.get("clean_val_nll", {}) if isinstance(wm.get("clean_val_nll"), dict) else {}

    def _b(d: Any, name: str) -> float | None:
        return _num(d.get(name, {}).get("numeric_acc")) if isinstance(d, dict) else None

    metrics: dict[str, float | None] = {
        "bb_full_z": _num(bb_full.get("z_score")),
        "bb_sander_z": _num(bb_sander.get("z_score")),
        "ow_orig_z": _num(ow_orig.get("center_z")),
        "ow_orig_tpr5": _num(ow_orig.get("tpr_at_5pct")),
        "ow_train_z": _num(ow_train.get("center_z")),
        "chat_gsm8k": _b(chat, "gsm8k"),
        "chat_svamp": _b(chat, "svamp"),
        "comp_gsm8k": _b(comp, "gsm8k"),
        "comp_svamp": _b(comp, "svamp"),
        "comp_math500": _b(comp, "math500"),
        "clean_nll": _num(cnll.get("overall_nll")),
        "severe_rep_pct": _num(bb.get("severe_rep_pct")),
    }

    has_live = any(v is not None for v in metrics.values())
    source = "live"
    if use_fallback and key in TABLE16_PANEL_A_FALLBACK:
        fb = TABLE16_PANEL_A_FALLBACK[key]
        used_fb = False
        for k, v in fb.items():
            if metrics[k] is None:
                metrics[k] = v
                used_fb = True
        if used_fb:
            source = "table16_fallback" if not has_live else "live+fallback"
    elif not has_live:
        source = "pending"

    return metrics, source


def build_summary(base_out_dir: Path, baselines_out_dir: Path, use_fallback: bool = True) -> dict[str, Any]:
    search_roots = [baselines_out_dir, base_out_dir]
    rows: list[dict[str, Any]] = []
    for key, section, md_label, latex_label, candidates in ROW_SPECS:
        metrics, source = _load_row_metrics(key, candidates, search_roots, use_fallback=use_fallback)
        rows.append(
            {
                "key": key,
                "section": section,
                "label": md_label,
                "latex_label": latex_label,
                "source": source,
                **metrics,
            }
        )
    return {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "base_out_dir": str(base_out_dir),
        "baselines_out_dir": str(baselines_out_dir),
        "rows": rows,
    }


def _fmt_md(v: float | None, fmt: str = ".2f", suffix: str = "", signed: bool = False) -> str:
    if v is None or not math.isfinite(float(v)):
        return "—"
    spec = ("+" + fmt) if signed else fmt
    return f"`{format(float(v), spec)}{suffix}`"


def _fmt_tex(v: float | None, fmt: str = ".2f", suffix: str = "", signed: bool = False) -> str:
    if v is None or not math.isfinite(float(v)):
        return "--"
    if signed:
        sign = "+" if v >= 0 else "-"
        return f"${sign}{format(abs(float(v)), fmt)}$"
    return f"{format(float(v), fmt)}{suffix}"


def render_markdown(payload: dict[str, Any]) -> str:
    lines = [
        "# Table 17 — GSM8K Math CoT Baseline Comparison (KGW n=1, Single Qwen2.5-0.5B)",
        "",
        f"- **Generated (UTC)**: `{payload['generated_utc']}`",
        "- **Protocol**: KGW $n=1$ (`simple_1`, $\\gamma=0.5, \\delta=3.0$), `Qwen2.5-14B-Instruct` -> `Qwen2.5-0.5B`, 2 epochs, seed 42.",
        "",
        "| Method | BB Full $z$ | BB Sander $z$ | OW orig $z$ | OW TPR@5% | OW train $z$ | Chat GSM8K | Chat SVAMP | Comp GSM8K | Comp SVAMP | MATH-500 | Clean NLL | Sev. Rep. | Status |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for r in payload["rows"]:
        lines.append(
            f"| `{r['label']}` | "
            f"{_fmt_md(r['bb_full_z'], '.2f', signed=True)} | "
            f"{_fmt_md(r['bb_sander_z'], '.2f', signed=True)} | "
            f"{_fmt_md(r['ow_orig_z'], '.2f', signed=True)} | "
            f"{_fmt_md(r['ow_orig_tpr5'], '.1f', '%')} | "
            f"{_fmt_md(r['ow_train_z'], '.2f', signed=True)} | "
            f"{_fmt_md(r['chat_gsm8k'], '.2f', '%')} | "
            f"{_fmt_md(r['chat_svamp'], '.2f', '%')} | "
            f"{_fmt_md(r['comp_gsm8k'], '.2f', '%')} | "
            f"{_fmt_md(r['comp_svamp'], '.2f', '%')} | "
            f"{_fmt_md(r['comp_math500'], '.2f', '%')} | "
            f"{_fmt_md(r['clean_nll'], '.4f')} | "
            f"{_fmt_md(r['severe_rep_pct'], '.2f', '%')} | "
            f"`{r['source']}` |"
        )
    lines.append("")
    return "\n".join(lines)


def render_latex_rows(payload: dict[str, Any]) -> str:
    section_headers = {
        "Reference models": r"\multicolumn{13}{l}{\textit{Reference models}} \\",
        "I. Before distillation": r"\multicolumn{13}{l}{\textbf{I. Before distillation}} \\",
        "II. During distillation (SFT)": r"\multicolumn{13}{l}{\textbf{II. During distillation (SFT)}} \\",
        "III. After distillation": r"\multicolumn{13}{l}{\textbf{III. After distillation}} \\",
        "Ours (II. During distillation)": r"\multicolumn{13}{l}{\textit{Ours (II. During distillation)}} \\",
    }
    lines: list[str] = ["% Auto-generated Table 17 rows for tab:math-cot-baselines"]
    prev_sec: str | None = None
    for r in payload["rows"]:
        sec = r["section"]
        if sec != prev_sec:
            if prev_sec is not None:
                lines.append(r"          \midrule")
            lines.append(f"          {section_headers[sec]}")
            prev_sec = sec
        is_wn = r["key"] == "wn"
        ow_mark = r"$^\ddagger$" if is_wn and r["ow_orig_z"] is not None else ""
        cells = [
            r["latex_label"],
            _fmt_tex(r["bb_full_z"], ".2f", signed=True),
            _fmt_tex(r["bb_sander_z"], ".2f", signed=True),
            _fmt_tex(r["ow_orig_z"], ".2f", signed=True) + ow_mark,
            _fmt_tex(r["ow_orig_tpr5"], ".1f", r"\%") + ow_mark,
            _fmt_tex(r["ow_train_z"], ".2f", signed=True) + ow_mark,
            _fmt_tex(r["chat_gsm8k"], ".2f", r"\%"),
            _fmt_tex(r["chat_svamp"], ".2f", r"\%"),
            _fmt_tex(r["comp_gsm8k"], ".2f", r"\%"),
            _fmt_tex(r["comp_svamp"], ".2f", r"\%"),
            _fmt_tex(r["comp_math500"], ".2f", r"\%"),
            _fmt_tex(r["clean_nll"], ".4f"),
            _fmt_tex(r["severe_rep_pct"], ".2f", r"\%"),
        ]
        if r["key"] in ("ours_m2", "ours_m3"):
            colored = [cells[0]] + [rf"\textcolor{{violet}}{{{c}}}" for c in cells[1:]]
            lines.append("          " + " & ".join(colored) + r" \\")
        else:
            lines.append("          " + " & ".join(cells) + r" \\")
    lines.append("")
    return "\n".join(lines)


def _run_self_test() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        bl = root / "baselines"
        # Populate one mock baseline (prune20) and one mock WN row
        for name, gsm_chat, gsm_comp, bb_z, ow_z in [
            ("bl_prune20_s42", 28.5, 31.0, 4.12, 7.55),
            ("bl_wn_s2.5_s42", 24.0, 26.5, -0.35, 7.79),
        ]:
            (bl / "eval_chat" / name).mkdir(parents=True)
            (bl / "eval_chat" / name / "math_5shot_metrics.json").write_text(
                json.dumps({"benchmarks": {"gsm8k": {"numeric_acc": gsm_chat}, "svamp": {"numeric_acc": 41.0}}}),
                encoding="utf-8",
            )
            (bl / "eval_5shot" / name).mkdir(parents=True)
            (bl / "eval_5shot" / name / "math_5shot_metrics.json").write_text(
                json.dumps(
                    {
                        "benchmarks": {
                            "gsm8k": {"numeric_acc": gsm_comp},
                            "svamp": {"numeric_acc": 45.0},
                            "math500": {"numeric_acc": 12.0},
                        }
                    }
                ),
                encoding="utf-8",
            )
            (bl / "wm_audit" / name).mkdir(parents=True)
            (bl / "wm_audit" / name / "ngram_eval_record.json").write_text(
                json.dumps(
                    {
                        "open_weight": {
                            "orig": {"center_z": ow_z, "tpr_at_5pct": 91.9},
                            "train": {"center_z": 13.8},
                        },
                        "blackbox_dolly": {
                            "bb_full_kgw": {"z_score": bb_z},
                            "bb_sander_filtered": {"z_score": bb_z - 0.1},
                            "severe_rep_pct": 38.2,
                        },
                        "clean_val_nll": {"overall_nll": 0.4123},
                    }
                ),
                encoding="utf-8",
            )

        payload = build_summary(root, bl, use_fallback=True)
        md = render_markdown(payload)
        tex = render_latex_rows(payload)
        assert len(payload["rows"]) == len(ROW_SPECS)
        assert "`28.50%`" in md and "`+4.12`" in md
        assert r"Unstructured Pruning (20\%) & $+4.12$" in tex
        assert r"WN (SFT)$^\ddagger$ & $-0.35$ & $-0.45$ & $+7.79$$^\ddagger$" in tex
        assert r"UP (DIPPER) {\scriptsize [NeurIPS 2023]} & -- & --" in tex
    print("[SELF-TEST PASSED] summarize_table17_baselines.py verified.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--base-out-dir",
        type=Path,
        default=REPO_ROOT / "diagnostics/results/math_distill/gsm8k_05b",
        help="Root directory holding existing Table 16 Panel A outputs.",
    )
    parser.add_argument(
        "--baselines-out-dir",
        type=Path,
        default=REPO_ROOT / "diagnostics/results/math_distill/gsm8k_05b/baselines",
        help="Output directory for Table 17 baseline evals and summary files.",
    )
    parser.add_argument(
        "--no-fallback",
        action="store_true",
        help="Disable Table 16 Panel A fallback values for Reference/Ours rows.",
    )
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()

    if args.self_test:
        _run_self_test()
        return

    base_out = args.base_out_dir if args.base_out_dir.is_absolute() else REPO_ROOT / args.base_out_dir
    bl_out = args.baselines_out_dir if args.baselines_out_dir.is_absolute() else REPO_ROOT / args.baselines_out_dir
    bl_out.mkdir(parents=True, exist_ok=True)

    payload = build_summary(base_out, bl_out, use_fallback=not args.no_fallback)
    (bl_out / "table17_math_baselines.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (bl_out / "TABLE17_MATH_BASELINES_SUMMARY.md").write_text(render_markdown(payload), encoding="utf-8")
    (bl_out / "table17_latex_rows.tex").write_text(render_latex_rows(payload), encoding="utf-8")
    print(f"[summary] Wrote {bl_out / 'TABLE17_MATH_BASELINES_SUMMARY.md'}")
    print(f"[summary] Wrote {bl_out / 'table17_latex_rows.tex'}")


if __name__ == "__main__":
    main()
