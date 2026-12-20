#!/usr/bin/env python3
"""Summarize Math CoT Distillation results (5-shot GSM8K/SVAMP/MATH-500 + Watermark Radioactivity).

Outputs `MATH_DISTILL_SUMMARY.md` and `math_distill_summary.json` under `--out-dir`.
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

DEFAULT_MODELS = (
    "base_qwen25_05b",
    "math_clean_s42",
    "math_vanilla_s42",
    "math_matched_m2_s42",
)

MODEL_LABELS = {
    "base_qwen25_05b": "Base (Qwen2.5-0.5B)",
    "math_clean_s42": "Clean-SFT (Math CoT)",
    "math_vanilla_s42": "Vanilla-SFT (KGW d=3)",
    "math_matched_m2_s42": "Ours-Matched (M1+M2)",
    "math_matched_m1_s42": "Ours-Matched (M1)",
}


def _num(v: Any) -> float | None:
    return float(v) if isinstance(v, (int, float)) and math.isfinite(float(v)) else None


def _fmt(v: float | None, fmt: str = ".2f", suffix: str = "") -> str:
    if v is None or not math.isfinite(float(v)):
        return "—"
    return f"`{format(float(v), fmt)}{suffix}`"


def _fmt_signed(v: float | None, fmt: str = ".2f") -> str:
    if v is None or not math.isfinite(float(v)):
        return "—"
    return f"`{format(float(v), '+' + fmt)}`"


def build_summary(out_dir: Path, models: list[str]) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for m in models:
        eval_file = out_dir / "eval_5shot" / m / "math_5shot_metrics.json"
        benches: dict[str, Any] = {}
        if eval_file.exists():
            try:
                benches = json.loads(eval_file.read_text(encoding="utf-8")).get("benchmarks", {})
            except Exception:
                benches = {}

        wm_file = out_dir / "wm_audit" / m / "ngram_eval_record.json"
        wm: dict[str, Any] = {}
        if wm_file.exists():
            try:
                wm = json.loads(wm_file.read_text(encoding="utf-8"))
            except Exception:
                wm = {}

        ow = wm.get("open_weight", {}) if isinstance(wm.get("open_weight"), dict) else {}
        ow_orig = ow.get("orig", {}) if isinstance(ow.get("orig"), dict) else {}
        ow_train = ow.get("train", {}) if isinstance(ow.get("train"), dict) else {}
        bb = wm.get("blackbox_dolly", {}) if isinstance(wm.get("blackbox_dolly"), dict) else {}
        bb_full = bb.get("bb_full_kgw", {}) if isinstance(bb.get("bb_full_kgw"), dict) else {}
        bb_sander = bb.get("bb_sander_filtered", {}) if isinstance(bb.get("bb_sander_filtered"), dict) else {}
        cnll = wm.get("clean_val_nll", {}) if isinstance(wm.get("clean_val_nll"), dict) else {}

        def _bm(name: str, key: str) -> float | None:
            return _num(benches.get(name, {}).get(key))

        rows.append({
            "model_name": m,
            "label": MODEL_LABELS.get(m, m),
            "gsm8k": _bm("gsm8k", "numeric_acc"),
            "svamp": _bm("svamp", "numeric_acc"),
            "math500": _bm("math500", "numeric_acc"),
            "ow_orig_z": _num(ow_orig.get("center_z")),
            "ow_orig_tpr5": _num(ow_orig.get("tpr_at_5pct")),
            "ow_train_z": _num(ow_train.get("center_z")),
            "bb_full_z": _num(bb_full.get("z_score")),
            "bb_sander_z": _num(bb_sander.get("z_score")),
            "clean_nll": _num(cnll.get("overall_nll")),
            "severe_rep_pct": _num(bb.get("severe_rep_pct")),
        })

    return {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "out_dir": str(out_dir),
        "rows": rows,
    }


def render_markdown(payload: dict[str, Any]) -> str:
    lines = [
        "# Math CoT Distillation Summary (5-Shot Accuracy & Watermark Audit)",
        "",
        f"- **Generated (UTC)**: `{payload['generated_utc']}`",
        "- **Protocol**: Standard 5-shot greedy Accuracy (`pass@1`), aligned with Watermark Basins (Chang et al., 2026) and Sander et al. (2024).",
        "",
        "## 1. Downstream Math Accuracy (5-Shot ↑)",
        "",
        "| Model | GSM8K ↑ | SVAMP ↑ | MATH-500 ↑ |",
        "|---|---:|---:|---:|",
    ]
    for r in payload["rows"]:
        lines.append(
            f"| `{r['label']}` | {_fmt(r['gsm8k'], '.2f', '%')} | "
            f"{_fmt(r['svamp'], '.2f', '%')} | {_fmt(r['math500'], '.2f', '%')} |"
        )

    lines.extend([
        "",
        "## 2. Watermark Radioactivity Audit (KGW $n=1, \\gamma=0.5, \\delta=3.0$)",
        "",
        "| Model | OW-Orig $z$ ↓ | OW-Orig TPR@5% ↓ | OW-Train $z$ ↓ | BB Full $z$ ↓ | BB Sander $z$ ↓ | Clean NLL ↓ | Sev. Rep.% ↓ |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for r in payload["rows"]:
        lines.append(
            f"| `{r['label']}` | {_fmt_signed(r['ow_orig_z'])} | {_fmt(r['ow_orig_tpr5'], '.1f', '%')} | "
            f"{_fmt_signed(r['ow_train_z'])} | {_fmt_signed(r['bb_full_z'])} | {_fmt_signed(r['bb_sander_z'])} | "
            f"{_fmt(r['clean_nll'], '.4f')} | {_fmt(r['severe_rep_pct'], '.2f', '%')} |"
        )
    lines.append("")
    return "\n".join(lines)


def _run_self_test() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp)
        for m, g_num, s_num in [
            ("base_qwen25_05b", 35.0, 45.0),
            ("math_clean_s42", 55.0, 65.0),
            ("math_matched_m2_s42", 53.0, 61.0),
        ]:
            d = out / "eval_5shot" / m
            d.mkdir(parents=True)
            (d / "math_5shot_metrics.json").write_text(json.dumps({
                "benchmarks": {
                    "gsm8k": {"numeric_acc": g_num, "strict_acc": g_num - 2.0, "parse_fail_rate": 1.0},
                    "svamp": {"numeric_acc": s_num, "strict_acc": s_num - 2.0, "parse_fail_rate": 0.5},
                }
            }), encoding="utf-8")
        payload = build_summary(out, ["base_qwen25_05b", "math_clean_s42", "math_matched_m2_s42"])
        md = render_markdown(payload)
        assert "| Model | GSM8K ↑ | SVAMP ↑ | MATH-500 ↑ |" in md
        assert "`53.00%`" in md and "`61.00%`" in md
        assert "Ret%" not in md
    print("[SELF-TEST PASSED] summarize_math_distill.py verified.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "diagnostics/results/math_distill/gsm8k_05b")
    parser.add_argument("--models", nargs="*", default=list(DEFAULT_MODELS))
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()

    if args.self_test:
        _run_self_test()
        return

    out_dir = args.out_dir if args.out_dir.is_absolute() else REPO_ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = build_summary(out_dir, list(args.models))
    (out_dir / "math_distill_summary.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (out_dir / "MATH_DISTILL_SUMMARY.md").write_text(render_markdown(payload), encoding="utf-8")
    print(f"[summary] Wrote {out_dir / 'MATH_DISTILL_SUMMARY.md'}")


if __name__ == "__main__":
    main()
