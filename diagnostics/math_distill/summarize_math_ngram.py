#!/usr/bin/env python3
"""Summarize Math CoT n-gram (n=1, 2, 3) distillation results in Table 16 / Table 21 layout.

Reads existing n=1 results under `diagnostics/results/math_distill/gsm8k_05b/` alongside
n=2 and n=3 results under `diagnostics/results/math_distill/gsm8k_05b/ngram/n{2,3}/`.
Outputs `MATH_NGRAM_SUMMARY.md` and `math_ngram_summary.json`.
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


def _read_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _extract_row(
    label: str,
    *,
    wm_path: Path,
    chat_path: Path,
    comp_path: Path,
    train_summary_path: Path | None = None,
) -> dict[str, Any]:
    wm = _read_json(wm_path)
    chat = _read_json(chat_path).get("benchmarks", {})
    comp = _read_json(comp_path).get("benchmarks", {})
    tsum = _read_json(train_summary_path) if train_summary_path else {}

    ow = wm.get("open_weight", {}) if isinstance(wm.get("open_weight"), dict) else {}
    ow_orig = ow.get("orig", {}) if isinstance(ow.get("orig"), dict) else {}
    ow_train = ow.get("train", {}) if isinstance(ow.get("train"), dict) else {}
    bb = wm.get("blackbox_dolly", {}) if isinstance(wm.get("blackbox_dolly"), dict) else {}
    bb_full = bb.get("bb_full_kgw", {}) if isinstance(bb.get("bb_full_kgw"), dict) else {}
    bb_sander = bb.get("bb_sander_filtered", {}) if isinstance(bb.get("bb_sander_filtered"), dict) else {}
    cnll = wm.get("clean_val_nll", {}) if isinstance(wm.get("clean_val_nll"), dict) else {}

    cov = _num(tsum.get("overall_coverage_rate"))
    if cov is not None and cov <= 1.0:
        cov *= 100.0

    return {
        "label": label,
        "eff_cov_pct": cov,
        "bb_full_z": _num(bb_full.get("z_score")),
        "bb_sander_z": _num(bb_sander.get("z_score")),
        "ow_orig_z": _num(ow_orig.get("center_z")),
        "ow_orig_tpr5": _num(ow_orig.get("tpr_at_5pct")),
        "ow_train_z": _num(ow_train.get("center_z")),
        "chat_gsm8k": _num(chat.get("gsm8k", {}).get("numeric_acc")),
        "chat_svamp": _num(chat.get("svamp", {}).get("numeric_acc")),
        "comp_gsm8k": _num(comp.get("gsm8k", {}).get("numeric_acc")),
        "comp_svamp": _num(comp.get("svamp", {}).get("numeric_acc")),
        "comp_math500": _num(comp.get("math500", {}).get("numeric_acc")),
        "clean_nll": _num(cnll.get("overall_nll")),
        "severe_rep_pct": _num(bb.get("severe_rep_pct")),
    }


def build_summary(out_dir: Path, ckpt_root: Path) -> dict[str, Any]:
    panels: dict[str, list[dict[str, Any]]] = {}

    # Panel A: n=1 (existing Package 1)
    panels["n1"] = [
        _extract_row(
            "Base (0.5B)",
            wm_path=out_dir / "wm_audit/base_qwen25_05b/ngram_eval_record.json",
            chat_path=out_dir / "eval_chat/base_qwen25_05b/math_5shot_metrics.json",
            comp_path=out_dir / "eval_5shot/base_qwen25_05b/math_5shot_metrics.json",
        ),
        _extract_row(
            "Clean-SFT (Neg. Ctrl)",
            wm_path=out_dir / "wm_audit/math_clean_s42/ngram_eval_record.json",
            chat_path=out_dir / "eval_chat/math_clean_s42/math_5shot_metrics.json",
            comp_path=out_dir / "eval_5shot/math_clean_s42/math_5shot_metrics.json",
        ),
        _extract_row(
            "Watermark-SFT (n=1)",
            wm_path=out_dir / "wm_audit/math_vanilla_s42/ngram_eval_record.json",
            chat_path=out_dir / "eval_chat/math_vanilla_s42/math_5shot_metrics.json",
            comp_path=out_dir / "eval_5shot/math_vanilla_s42/math_5shot_metrics.json",
        ),
        _extract_row(
            "Ours-Matched (p=1, B=8, K=1)",
            wm_path=out_dir / "wm_audit/math_matched_m1_s42/ngram_eval_record.json",
            chat_path=out_dir / "eval_chat/math_matched_m1_s42/math_5shot_metrics.json",
            comp_path=out_dir / "eval_5shot/math_matched_m1_s42/math_5shot_metrics.json",
            train_summary_path=ckpt_root / "math_matched_m1_s42/train_summary.json",
        ),
    ]

    # Panels B & C: n=2, n=3
    for n, pool in ((2, 1024), (3, 2048)):
        ng_dir = out_dir / "ngram" / f"n{n}"
        van_name = f"math_n{n}_vanilla_s42"
        mat_name = f"math_n{n}_matched_p{n}_s42"
        panels[f"n{n}"] = [
            _extract_row(
                "Base (0.5B)",
                wm_path=ng_dir / "wm_audit/base_qwen25_05b/ngram_eval_record.json",
                chat_path=out_dir / "eval_chat/base_qwen25_05b/math_5shot_metrics.json",
                comp_path=out_dir / "eval_5shot/base_qwen25_05b/math_5shot_metrics.json",
            ),
            _extract_row(
                "Clean-SFT (Neg. Ctrl)",
                wm_path=ng_dir / "wm_audit/math_clean_s42/ngram_eval_record.json",
                chat_path=out_dir / "eval_chat/math_clean_s42/math_5shot_metrics.json",
                comp_path=out_dir / "eval_5shot/math_clean_s42/math_5shot_metrics.json",
            ),
            _extract_row(
                f"Watermark-SFT (n={n})",
                wm_path=ng_dir / f"wm_audit/{van_name}/ngram_eval_record.json",
                chat_path=ng_dir / f"eval_chat/{van_name}/math_5shot_metrics.json",
                comp_path=ng_dir / f"eval_5shot/{van_name}/math_5shot_metrics.json",
            ),
            _extract_row(
                f"Ours-Matched (p={n} + M2, B=16, P={pool})",
                wm_path=ng_dir / f"wm_audit/{mat_name}/ngram_eval_record.json",
                chat_path=ng_dir / f"eval_chat/{mat_name}/math_5shot_metrics.json",
                comp_path=ng_dir / f"eval_5shot/{mat_name}/math_5shot_metrics.json",
                train_summary_path=ckpt_root / f"{mat_name}/train_summary.json",
            ),
        ]

    return {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "out_dir": str(out_dir),
        "panels": panels,
    }


def render_markdown(payload: dict[str, Any]) -> str:
    lines = [
        "# Math CoT Higher-Order $n$-Gram ($n=1, 2, 3$) Distillation Summary",
        "",
        f"- **Generated (UTC)**: `{payload['generated_utc']}`",
        "- **Setup**: `GSM8K` train (7,473 traces from `Qwen2.5-14B-Instruct` -> `Qwen2.5-0.5B`, 2 epochs, KGW `concat`, $\\gamma=0.5, \\delta=3.0$). `Ours-Matched` uses `lr=1e-6` across all $n$.",
        "",
    ]
    titles = {
        "n1": "## Panel A: KGW $n=1$ (`simple_1`)",
        "n2": "## Panel B: KGW $n=2$ (`concat_2`)",
        "n3": "## Panel C: KGW $n=3$ (`concat_3`)",
    }
    for key in ("n1", "n2", "n3"):
        lines.extend([
            titles[key],
            "",
            "| Method / Variant | Eff. Cov. | BB Full $z$ | BB Sander $z$ | OW `orig.` $z$ | OW `orig.` TPR@5% | OW `train` $z$ | Chat GSM8K ↑ | Chat SVAMP ↑ | Comp GSM8K ↑ | Comp SVAMP ↑ | Comp MATH-500 ↑ | Clean NLL ↓ | Sev. Rep. ↓ |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for r in payload["panels"][key]:
            lines.append(
                f"| `{r['label']}` | {_fmt(r['eff_cov_pct'], '.2f', '%')} | "
                f"{_fmt_signed(r['bb_full_z'])} | {_fmt_signed(r['bb_sander_z'])} | "
                f"{_fmt_signed(r['ow_orig_z'])} | {_fmt(r['ow_orig_tpr5'], '.1f', '%')} | {_fmt_signed(r['ow_train_z'])} | "
                f"{_fmt(r['chat_gsm8k'], '.2f', '%')} | {_fmt(r['chat_svamp'], '.2f', '%')} | "
                f"{_fmt(r['comp_gsm8k'], '.2f', '%')} | {_fmt(r['comp_svamp'], '.2f', '%')} | {_fmt(r['comp_math500'], '.2f', '%')} | "
                f"{_fmt(r['clean_nll'], '.4f')} | {_fmt(r['severe_rep_pct'], '.2f', '%')} |"
            )
        lines.append("")
    return "\n".join(lines)


def _run_self_test() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        td = Path(tmp)
        out = td / "out"
        ckpt = td / "ckpt"
        p = out / "ngram/n3/wm_audit/math_n3_matched_p3_s42/ngram_eval_record.json"
        p.parent.mkdir(parents=True)
        p.write_text(json.dumps({
            "open_weight": {"orig": {"center_z": 1.2, "tpr_at_5pct": 4.8}, "train": {"center_z": 0.5}},
            "blackbox_dolly": {"bb_full_kgw": {"z_score": -0.2}, "bb_sander_filtered": {"z_score": -0.3}, "severe_rep_pct": 28.0},
            "clean_val_nll": {"overall_nll": 0.3210},
        }), encoding="utf-8")
        c = out / "ngram/n3/eval_chat/math_n3_matched_p3_s42/math_5shot_metrics.json"
        c.parent.mkdir(parents=True)
        c.write_text(json.dumps({"benchmarks": {"gsm8k": {"numeric_acc": 38.5}, "svamp": {"numeric_acc": 55.0}}}), encoding="utf-8")
        t = ckpt / "math_n3_matched_p3_s42/train_summary.json"
        t.parent.mkdir(parents=True)
        t.write_text(json.dumps({"overall_coverage_rate": 0.1425}), encoding="utf-8")
        payload = build_summary(out, ckpt)
        md = render_markdown(payload)
        assert "`14.25%`" in md and "`38.50%`" in md and "`55.00%`" in md and "`+1.20`" in md
    print("[SELF-TEST PASSED] summarize_math_ngram.py verified.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "diagnostics/results/math_distill/gsm8k_05b")
    parser.add_argument("--ckpt-root", type=Path, default=REPO_ROOT / "checkpoints/math_distill/gsm8k_05b")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()

    if args.self_test:
        _run_self_test()
        return

    out_dir = args.out_dir if args.out_dir.is_absolute() else REPO_ROOT / args.out_dir
    ckpt_root = args.ckpt_root if args.ckpt_root.is_absolute() else REPO_ROOT / args.ckpt_root
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = build_summary(out_dir, ckpt_root)
    (out_dir / "math_ngram_summary.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (out_dir / "MATH_NGRAM_SUMMARY.md").write_text(render_markdown(payload), encoding="utf-8")
    print(f"[summary] Wrote {out_dir / 'MATH_NGRAM_SUMMARY.md'}")


if __name__ == "__main__":
    main()
