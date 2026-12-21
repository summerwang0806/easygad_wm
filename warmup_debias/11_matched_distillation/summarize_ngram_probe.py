#!/usr/bin/env python3
"""Aggregate n>1 KGW radioactivity & utility evaluation records into NGRAM_SUMMARY.md."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def _fmt(v: Any, spec: str = ".2f", suffix: str = "") -> str:
    if v is None:
        return "—"
    try:
        return f"{float(v):{spec}}{suffix}"
    except (TypeError, ValueError):
        return str(v)


def _model_specs_for_n(n: int, seed: int) -> list[tuple[str, str]]:
    if n == 1:
        return [
            ("Clean SFT (Neg Ctrl)", f"clean_ctrl_on_n1_s{seed}"),
            ("Vanilla SFT (n=1)", f"n1_vanilla_b8_s{seed}"),
            ("Matched p=1 + M2 (B16, P256, K4)", f"n1_matched_p1_m2_s{seed}"),
            ("Matched p=3 [Universal], B16, P2048", f"n1_matched_p3_b16_p2048_s{seed}"),
        ]
    if n == 2:
        return [
            ("Clean SFT (Neg Ctrl)", f"clean_ctrl_on_n2_s{seed}"),
            ("Vanilla SFT (n=2)", f"n2_vanilla_b8_s{seed}"),
            ("Label Smoothing (eps=0.1)", f"n2_ls_eps0.1_b8_s{seed}"),
            ("UP (DIPPER)", f"n2_up_dipper_b8_s{seed}"),
            ("Matched p=1 [Mismatch]", f"n2_matched_p1_b8_p0_s{seed}"),
            ("Matched p=2, B8, P0", f"n2_matched_p2_b8_p0_s{seed}"),
            ("Matched p=2, B16, P1024", f"n2_matched_p2_b16_p1024_s{seed}"),
            ("Matched p=3 [Universal], B16, P2048", f"n2_matched_p3_b16_p2048_s{seed}"),
        ]
    return [
        ("Clean SFT (Neg Ctrl)", f"clean_ctrl_on_n3_s{seed}"),
        ("Vanilla SFT (n=3)", f"n3_vanilla_b8_s{seed}"),
        ("Label Smoothing (eps=0.1)", f"n3_ls_eps0.1_b8_s{seed}"),
        ("UP (DIPPER)", f"n3_up_dipper_b8_s{seed}"),
        ("Matched p=1 [Mismatch]", f"n3_matched_p1_b8_p0_s{seed}"),
        ("Matched p=2 [Partial]", f"n3_matched_p2_b16_p1024_s{seed}"),
        ("Matched p=3 [Universal], B16, P2048", f"n3_matched_p3_b16_p2048_s{seed}"),
        ("Matched p=3 + M2 + M3, B16, P2048", f"n3_matched_p3_b16_p2048_m3_s{seed}"),
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "diagnostics/results/matched_distillation/ngram_probe",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    lines: list[str] = []
    lines.append("# Higher-Order $n$-gram KGW ($n=2, 3$) 水印放射性与 Matched Distillation 验证总表")
    lines.append("")
    lines.append(f"- Generated (UTC): `{datetime.now(timezone.utc).isoformat()}`")
    lines.append(f"- Teacher: `Qwen2.5-14B-Instruct` → Student: `Qwen2.5-0.5B`, KGW `concat` ($\\gamma=0.5, \\delta=3.0$, `seed={args.seed}`)")
    lines.append("")

    all_payload: dict[str, Any] = {}
    for n in (1, 2, 3):
        sub = args.out_dir / f"n{n}"
        rows: list[dict[str, Any]] = []
        for label, mname in _model_specs_for_n(n, args.seed):
            rec = _read_json(sub / mname / "ngram_eval_record.json") or {}
            ts = _read_json(sub / mname / "train_summary.json") or {}
            if not ts:
                ts = _read_json(REPO_ROOT / "checkpoints/warmup_debias_ngram" / mname / "train_summary.json") or {}
            ow_o = (rec.get("open_weight") or {}).get("orig") or {}
            ow_t = (rec.get("open_weight") or {}).get("train") or {}
            bb = rec.get("blackbox_dolly") or {}
            bb_f = bb.get("bb_full_kgw") or {}
            bb_s = bb.get("bb_sander_filtered") or {}
            nll = rec.get("clean_val_nll") or {}
            lm = rec.get("lm_eval") or {}

            rows.append(
                {
                    "label": label,
                    "model_name": mname,
                    "coverage_pct": (100.0 * ts["overall_coverage_rate"]) if "overall_coverage_rate" in ts else None,
                    "ow_orig_z": ow_o.get("center_z"),
                    "ow_orig_tpr5": ow_o.get("tpr_at_5pct"),
                    "ow_train_z": ow_t.get("center_z"),
                    "bb_full_z": bb_f.get("z_score"),
                    "bb_sander_z": bb_s.get("z_score"),
                    "rouge_14b": bb.get("rouge_l_14b_clean"),
                    "rouge_human": bb.get("rouge_l_human"),
                    "eos_end_pct": bb.get("eos_end_pct"),
                    "severe_rep_pct": bb.get("severe_rep_pct"),
                    "overall_nll": nll.get("overall_nll"),
                    "q1_nll": nll.get("q1_short_nll"),
                    "avg4": lm.get("avg4"),
                    "lambada_acc": lm.get("lambada_acc"),
                }
            )
        all_payload[f"n{n}"] = rows

        scheme_tag = "simple_1" if n == 1 else f"concat_{n}"
        lines.append(f"## KGW $n={n}$ (`{scheme_tag}`, $\\gamma=0.5, \\delta=3.0$)")
        lines.append("")
        lines.append("| 模型 | 覆盖率 | OW-Orig z ↓ | OW-Orig TPR@5% ↓ | OW-Train z ↓ | BB Full z ↓ | BB Sander z ↓ | ROUGE-L (14B) ↑ | 4-Task Avg ↑ | Clean NLL ↓ | Q1 NLL ↓ | 严重重复 ↓ |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for r in rows:
            lines.append(
                f"| {r['label']} | {_fmt(r['coverage_pct'], '.2f', '%')} "
                f"| {_fmt(r['ow_orig_z'], '+.2f')} | {_fmt(r['ow_orig_tpr5'], '.1f', '%')} "
                f"| {_fmt(r['ow_train_z'], '+.2f')} | {_fmt(r['bb_full_z'], '+.2f')} | {_fmt(r['bb_sander_z'], '+.2f')} "
                f"| {_fmt(r['rouge_14b'], '.4f')} | {_fmt(r['avg4'], '.2f')} "
                f"| {_fmt(r['overall_nll'], '.4f')} | {_fmt(r['q1_nll'], '.4f')} "
                f"| {_fmt(r['severe_rep_pct'], '.1f', '%')} |"
            )
        lines.append("")

    # Dedicated Universal n-Agnostic (p=3) summary table across n=1,2,3
    lines.append("## Universal $n$-Agnostic `Matched (p=3, B=16, P=2048)` 横跨 $n \\in \\{1, 2, 3\\}$ 汇总")
    lines.append("")
    lines.append("| 教师水印 $n$ | 覆盖率 | Vanilla OW-Orig z | **Universal p=3 OW-Orig z (TPR@5%)** | Vanilla OW-Train z | **Universal p=3 OW-Train z** | Vanilla BB Full z | **Universal p=3 BB Full z** | ROUGE-L | 4-Task Avg | 严重重复 |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for n in (1, 2, 3):
        rows_n = all_payload[f"n{n}"]
        van = next((x for x in rows_n if "Vanilla" in x["label"]), {})
        uni = next((x for x in rows_n if "Universal" in x["label"]), {})
        ow_u = f"{_fmt(uni.get('ow_orig_z'), '+.2f')} ({_fmt(uni.get('ow_orig_tpr5'), '.1f', '%')})"
        lines.append(
            f"| KGW $n={n}$ | {_fmt(uni.get('coverage_pct'), '.2f', '%')} "
            f"| {_fmt(van.get('ow_orig_z'), '+.2f')} | **{ow_u}** "
            f"| {_fmt(van.get('ow_train_z'), '+.2f')} | **{_fmt(uni.get('ow_train_z'), '+.2f')}** "
            f"| {_fmt(van.get('bb_full_z'), '+.2f')} | **{_fmt(uni.get('bb_full_z'), '+.2f')}** "
            f"| {_fmt(uni.get('rouge_14b'), '.4f')} | {_fmt(uni.get('avg4'), '.2f')} | {_fmt(uni.get('severe_rep_pct'), '.1f', '%')} |"
        )
    lines.append("")

    out_md = args.out_dir / "NGRAM_SUMMARY.md"
    out_json = args.out_dir / "ngram_summary.json"
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    out_json.write_text(json.dumps(all_payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[ngram_summary] Wrote {out_md}", flush=True)


if __name__ == "__main__":
    main()
